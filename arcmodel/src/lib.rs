//! ARC 1.0's text path on tensors a [`tiermem::Manager`] holds: the shared
//! trunk (decoder layers 0 to 11 and the final norm), and the single layers of
//! the question head above it (12 to 23). The design, the formulas and their
//! sources are in `docs/design/arc-forward.md`.
//!
//! Weights stay in the types `weights::arc::load` gave them (BF16, and two F32
//! tensors in each linear attention layer) under the manager's budget.
//! Activations are F32 and are ordinary cutile allocations, outside the budget.

mod attention;
mod linear_attention;
mod mixer;
mod mlp;
mod question;
pub mod rope;
mod signals;
mod trunk;

pub use mixer::{Tap, is_full_attention, mixer, mixer_tapped};
pub use mlp::mlp;
pub use question::{Answer, Question, QuestionKind, question, question_with};
pub use signals::{PII_PAYLOAD, Signals, TOPIC_DOMAIN, TOPIC_OPERATION, signals};
pub use trunk::{Embedding, VOCABULARY, embed, embed_with, layer, trunk, trunk_with};

use std::fmt;

use cutile::prelude::Tensor;
use tiermem::{TensorId, TierError};
use tilekernels::{KernelError, tiles};
use weights::arc::{ArcWeights, MODEL, UPPER};

/// Decoder layers in the trunk.
pub const LAYERS: usize = 12;
/// Decoder layers of the whole model: the question head's run the upper ones,
/// [`LAYERS`] to `DEPTH - 1`, on top of the trunk's.
pub const DEPTH: usize = 24;
/// The width of a hidden state.
pub const HIDDEN: usize = 1024;
/// The longest sequence the model takes, the one its kernels take: [`trunk`],
/// [`embed`] and each layer's mixer half refuse a longer one.
pub const MAX_TOKENS: usize = tiles::MAX_SEQUENCE;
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

/// The id of the tensor `name` of `file`, one of the loaded files.
fn find(arc: &ArcWeights, file: &str, name: String) -> Result<TensorId, ModelError> {
    arc.find(file, &name)
        .and_then(|t| t.id)
        .ok_or(ModelError::Missing(name))
}

/// The id of a tensor of the model file, by its name below
/// `model.language_model.`.
pub(crate) fn weight(arc: &ArcWeights, name: &str) -> Result<TensorId, ModelError> {
    find(arc, MODEL, format!("{PREFIX}{name}"))
}

/// The file that holds decoder layer `layer`, and the name there of its tensor
/// `name`: the upper layers' names have no prefix.
fn layer_tensor(layer: usize, name: &str) -> (&'static str, String) {
    if layer < LAYERS {
        (MODEL, format!("{PREFIX}layers.{layer}.{name}"))
    } else {
        (UPPER, format!("layers.{layer}.{name}"))
    }
}

/// The id of a tensor of decoder layer `layer`, by its name within it.
pub(crate) fn layer_weight(
    arc: &ArcWeights,
    layer: usize,
    name: &str,
) -> Result<TensorId, ModelError> {
    let (file, full) = layer_tensor(layer, name);
    find(arc, file, full)
}

/// Checks that `layer` is one of ARC's and `shape` is
/// `[tokens, HIDDEN]` with at most `max_tokens` tokens.
pub(crate) fn check_hidden(
    layer: usize,
    shape: &[i32],
    max_tokens: usize,
) -> Result<(), ModelError> {
    if layer >= DEPTH {
        return Err(ModelError::Input(format!(
            "ARC has layers 0 to {}, not {layer}",
            DEPTH - 1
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
        // 65 and 512: past one block of the kernels, up to their limit.
        for tokens in [1, 23, 64, 65, 512] {
            assert_eq!(refused(0, &[tokens, H], MAX_TOKENS), None, "{tokens}");
        }
        assert_eq!(refused(LAYERS - 1, &[1, H], MAX_TOKENS), None);
    }

    #[test]
    fn the_upper_layers_are_accepted() {
        assert_eq!((LAYERS, DEPTH), (12, 24));
        for layer in [LAYERS, DEPTH - 1] {
            assert_eq!(refused(layer, &[1, H], MAX_TOKENS), None, "{layer}");
        }
    }

    #[test]
    fn a_layer_past_arc_is_refused_and_the_message_names_the_range() {
        let why = refused(DEPTH, &[1, H], MAX_TOKENS).expect("layer 24");
        assert!(why.contains("ARC has layers 0 to 23, not 24"), "{why}");
    }

    #[test]
    fn a_layers_weights_are_looked_up_in_the_file_that_holds_it() {
        let lower = |i: usize| format!("model.language_model.layers.{i}.mlp.up_proj.weight");
        for i in [0, LAYERS - 1] {
            assert_eq!(layer_tensor(i, "mlp.up_proj.weight"), (MODEL, lower(i)));
        }
        // The upper file's names have no prefix.
        for i in [LAYERS, DEPTH - 1] {
            let name = format!("layers.{i}.mlp.up_proj.weight");
            assert_eq!(layer_tensor(i, "mlp.up_proj.weight"), (UPPER, name));
        }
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
        let why = refused(0, &[513, H], MAX_TOKENS).expect("513 tokens");
        assert!(why.contains("1 to 512 tokens"), "{why}");
    }

    #[test]
    fn without_a_limit_the_same_sequence_is_accepted() {
        // The MLP half has no limit of its own.
        let over = MAX_TOKENS as i32 + 1;
        assert_eq!(refused(0, &[over, H], usize::MAX), None);
    }
}
