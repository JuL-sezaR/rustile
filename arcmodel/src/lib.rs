//! ARC 1.0's shared trunk (the text path of decoder layers 0 to 11) on
//! tensors a [`tiermem::Manager`] holds. The design, the formulas and their
//! sources are in `docs/design/arc-forward.md`.
//!
//! Weights stay in their stored types (BF16, two F32 tensors) under the
//! manager's budget. Activations are F32 and are ordinary cutile
//! allocations, outside the budget.

mod attention;
mod linear_attention;
mod mixer;
mod mlp;
pub mod rope;
mod signals;
mod trunk;

pub use mixer::{Tap, is_full_attention, mixer, mixer_tapped};
pub use mlp::mlp;
pub use signals::{PII_PAYLOAD, Signals, TOPIC_DOMAIN, TOPIC_OPERATION, signals};
pub use trunk::{VOCABULARY, embed, layer, trunk};

use std::fmt;

use cutile::prelude::Tensor;
use tiermem::{TensorId, TierError};
use tilekernels::KernelError;
use weights::arc::{ArcWeights, MODEL};

/// Decoder layers in the trunk.
pub const LAYERS: usize = 12;
/// The width of a hidden state.
pub const HIDDEN: usize = 1024;
/// The longest sequence the model takes: [`trunk`], [`embed`] and each
/// layer's mixer half refuse a longer one. Some kernels can take more, but the
/// model as a whole has been checked at no more than this.
pub const MAX_TOKENS: usize = 64;
/// The epsilon of every norm.
pub const EPS: f32 = 1e-6;

const PREFIX: &str = "model.language_model.";

#[derive(Debug)]
pub enum ModelError {
    Tier(TierError),
    Kernel(KernelError),
    /// A cutile or CUDA failure outside a kernel wrapper.
    Device(cutile::error::Error),
    /// A tensor the model needs is not among the loaded weights.
    Missing(String),
    /// The arguments do not fit the model. Nothing was launched.
    Input(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ModelError::Tier(e) => write!(f, "{e}"),
            ModelError::Kernel(e) => write!(f, "{e}"),
            ModelError::Device(e) => write!(f, "device error: {e}"),
            ModelError::Missing(name) => write!(f, "no weight named {name}"),
            ModelError::Input(why) => write!(f, "bad input: {why}"),
        }
    }
}

impl std::error::Error for ModelError {}

impl From<TierError> for ModelError {
    fn from(e: TierError) -> Self {
        ModelError::Tier(e)
    }
}

impl From<KernelError> for ModelError {
    fn from(e: KernelError) -> Self {
        ModelError::Kernel(e)
    }
}

impl From<cutile::error::Error> for ModelError {
    fn from(e: cutile::error::Error) -> Self {
        ModelError::Device(e)
    }
}

impl From<cutile::prelude::DeviceError> for ModelError {
    fn from(e: cutile::prelude::DeviceError) -> Self {
        ModelError::Device(e.into())
    }
}

/// The id of a tensor of the model file, by its name below
/// `model.language_model.`.
pub(crate) fn weight(arc: &ArcWeights, name: &str) -> Result<TensorId, ModelError> {
    let full = format!("{PREFIX}{name}");
    arc.find(MODEL, &full)
        .and_then(|t| t.id)
        .ok_or(ModelError::Missing(full))
}

/// The id of a tensor of decoder layer `layer`, by its name within it.
pub(crate) fn layer_weight(
    arc: &ArcWeights,
    layer: usize,
    name: &str,
) -> Result<TensorId, ModelError> {
    weight(arc, &format!("layers.{layer}.{name}"))
}

/// Checks that `layer` is one of the trunk's and `shape` is
/// `[tokens, HIDDEN]` with at most `max_tokens` tokens.
pub(crate) fn check_hidden(
    layer: usize,
    shape: &[i32],
    max_tokens: usize,
) -> Result<(), ModelError> {
    if layer >= LAYERS {
        return Err(ModelError::Input(format!(
            "the trunk has layers 0 to {}, not {layer}",
            LAYERS - 1
        )));
    }
    match shape {
        [tokens, width] if *tokens > 0 && *width as usize == HIDDEN => {
            if *tokens as usize > max_tokens {
                return Err(ModelError::Input(format!(
                    "a sequence has 1 to {max_tokens} tokens, not {tokens}"
                )));
            }
            Ok(())
        }
        other => Err(ModelError::Input(format!(
            "a hidden state is [tokens, {HIDDEN}], not {other:?}"
        ))),
    }
}

/// [`check_hidden`] for a layer's MLP half, which holds no sequence in one
/// tile and has no limit on the tokens.
pub(crate) fn check_mlp_input(layer: usize, x: &Tensor<f32>) -> Result<(), ModelError> {
    check_hidden(layer, x.shape(), usize::MAX)
}

/// [`check_hidden`] for a layer's mixer half, which holds the whole sequence:
/// at most [`MAX_TOKENS`] tokens.
pub(crate) fn check_mixer_input(layer: usize, x: &Tensor<f32>) -> Result<(), ModelError> {
    check_hidden(layer, x.shape(), MAX_TOKENS)
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: i32 = HIDDEN as i32;

    fn refused(layer: usize, shape: &[i32], max_tokens: usize) -> Option<String> {
        match check_hidden(layer, shape, max_tokens) {
            Err(ModelError::Input(why)) => Some(why),
            Ok(()) => None,
            Err(other) => panic!("not an input error: {other}"),
        }
    }

    #[test]
    fn a_hidden_state_of_the_right_shape_is_accepted() {
        for tokens in [1, 23, 64] {
            assert_eq!(refused(0, &[tokens, H], MAX_TOKENS), None, "{tokens}");
        }
        assert_eq!(refused(LAYERS - 1, &[1, H], MAX_TOKENS), None);
    }

    #[test]
    fn a_layer_past_the_trunk_is_refused() {
        let why = refused(LAYERS, &[1, H], MAX_TOKENS).expect("layer 12");
        assert!(why.contains("layers 0 to 11"), "{why}");
    }

    #[test]
    fn no_tokens_the_wrong_width_and_the_wrong_rank_are_refused() {
        assert!(refused(0, &[0, H], MAX_TOKENS).is_some());
        assert!(refused(0, &[1, H - 1], MAX_TOKENS).is_some());
        assert!(refused(0, &[H], MAX_TOKENS).is_some());
        assert!(refused(0, &[1, 1, H], MAX_TOKENS).is_some());
    }

    #[test]
    fn a_sequence_over_the_limit_is_refused_and_the_message_names_it() {
        // The model's own limit, not the longer one of the kernels.
        let why = refused(0, &[65, H], MAX_TOKENS).expect("65 tokens");
        assert!(why.contains("1 to 64 tokens"), "{why}");
    }

    #[test]
    fn without_a_limit_the_same_sequence_is_accepted() {
        // The MLP half has no limit of its own.
        let over = MAX_TOKENS as i32 + 1;
        assert_eq!(refused(0, &[over, H], usize::MAX), None);
    }
}
