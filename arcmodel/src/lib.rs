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
mod trunk;

pub use mixer::{Tap, is_full_attention, mixer, mixer_tapped};
pub use mlp::mlp;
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

/// Checks that `layer` is one of the trunk's and `x` is `[tokens, HIDDEN]`.
pub(crate) fn check_layer_input(layer: usize, x: &Tensor<f32>) -> Result<(), ModelError> {
    if layer >= LAYERS {
        return Err(ModelError::Input(format!(
            "the trunk has layers 0 to {}, not {layer}",
            LAYERS - 1
        )));
    }
    match x.shape() {
        [tokens, width] if *tokens > 0 && *width as usize == HIDDEN => Ok(()),
        other => Err(ModelError::Input(format!(
            "a hidden state is [tokens, {HIDDEN}], not {other:?}"
        ))),
    }
}
