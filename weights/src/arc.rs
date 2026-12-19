//! ARC 1.0's weight files (`rayline-ai/ARC-1.0`, release `20261111`) and the
//! residency hints for them.
//!
//! The shared lower layers (0 to 11), the final norm and the signal heads are
//! `Hot`; everything else (the embedding table, the vision tower, the routing
//! heads, the question head's upper layers and pointer) is `Evictable`. See
//! `docs/design/arc-weights.md`, decision 2.
//!
//! The question head's upper layers are stored in F32 and loaded in BF16,
//! except their linear attention rates and mixer norms, which stay F32 as in
//! the lower layers. See `docs/design/arc-forward.md`, "The question head".

use std::path::Path;

use tiermem::{Hint, Manager, TensorId};

use crate::{Element, LoadError, LoadedTensor, load_file_as, unregister_all};

pub const MODEL: &str = "model.safetensors";
pub const UPPER: &str = "question_head/qh4in-full-e3/upper.safetensors";
pub const POINTER: &str = "question_head/qh4in-full-e3/pointer.safetensors";

/// The embedding table's name in [`MODEL`].
pub const EMBEDDING: &str = "model.language_model.embed_tokens.weight";
/// The final norm's name in [`MODEL`].
pub const NORM: &str = "model.language_model.norm.weight";

/// Hot for the shared lower layers, the final norm and the signal heads of
/// [`MODEL`]; Evictable for everything else.
pub fn hint(file: &str, name: &str) -> Hint {
    let hot = file == MODEL
        && (name.starts_with("model.language_model.layers.")
            || name == NORM
            || name.starts_with("signals."));
    if hot { Hint::Hot } else { Hint::Evictable }
}

/// The ends of the names in [`UPPER`] that stay F32: the two kinds that
/// [`MODEL`] itself holds in F32.
const UPPER_F32: [&str; 2] = ["linear_attn.A_log", "linear_attn.norm.weight"];

/// The type to load tensor `name` of `file` as, given the type it is stored
/// in: BF16 for the F32 tensors of [`UPPER`] but those in [`UPPER_F32`], as
/// Rayline's engine rounds them; the stored type for everything else.
fn element(file: &str, name: &str, stored: Element) -> Element {
    let round =
        file == UPPER && stored == Element::F32 && !UPPER_F32.iter().any(|end| name.ends_with(end));
    if round { Element::BF16 } else { stored }
}

/// The tensors of the three files, in file order.
#[derive(Debug, Clone)]
pub struct ArcWeights {
    pub model: Vec<LoadedTensor>,
    pub upper: Vec<LoadedTensor>,
    pub pointer: Vec<LoadedTensor>,
}

/// Loads [`MODEL`], [`UPPER`] and [`POINTER`] from `dir`, in that order, with
/// [`hint`]; the upper layers are rounded to BF16 (see the module's
/// documentation). If a later file fails, the tensors of the earlier files are
/// unregistered too and the host memory they held is unlocked, as in
/// [`load_file_as`].
pub fn load(mgr: &mut Manager, dir: &Path) -> Result<ArcWeights, LoadError> {
    let mut done: Vec<Vec<LoadedTensor>> = Vec::with_capacity(3);
    for file in [MODEL, UPPER, POINTER] {
        let loaded = load_file_as(
            mgr,
            &dir.join(file),
            &|name| hint(file, name),
            &|name, stored| element(file, name, stored),
        );
        match loaded {
            Ok(loaded) => done.push(loaded),
            Err(e) => {
                for loaded in &done {
                    unregister_all(mgr, loaded);
                }
                mgr.release_host_memory();
                return Err(e);
            }
        }
    }
    let [model, upper, pointer]: [Vec<LoadedTensor>; 3] =
        done.try_into().expect("one list per file");
    Ok(ArcWeights {
        model,
        upper,
        pointer,
    })
}

impl ArcWeights {
    /// The ids of decoder layer `i` (0 to 23), in file order: layers 0 to 11
    /// from [`MODEL`], 12 to 23 from [`UPPER`]. Panics if `i > 23`.
    pub fn layer(&self, i: usize) -> Vec<TensorId> {
        assert!(i <= 23, "ARC has decoder layers 0 to 23, not {i}");
        // The trailing dot keeps layer 1 from matching layers 10 and 11.
        let (tensors, prefix) = if i < 12 {
            (&self.model, format!("model.language_model.layers.{i}."))
        } else {
            (&self.upper, format!("layers.{i}."))
        };
        tensors
            .iter()
            .filter(|t| t.name.starts_with(&prefix))
            .filter_map(|t| t.id)
            .collect()
    }

    /// The embedding table, [`EMBEDDING`], or `None` if the model file's
    /// tensors have no table.
    pub fn embedding(&self) -> Option<TensorId> {
        self.find(MODEL, EMBEDDING).and_then(|t| t.id)
    }

    /// A tensor by file (one of [`MODEL`], [`UPPER`] and [`POINTER`]) and
    /// name.
    pub fn find(&self, file: &str, name: &str) -> Option<&LoadedTensor> {
        let tensors = match file {
            MODEL => &self.model,
            UPPER => &self.upper,
            POINTER => &self.pointer,
            _ => return None,
        };
        tensors.iter().find(|t| t.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_lower_layers_norm_and_signal_heads_are_hot() {
        for name in [
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            "model.language_model.layers.11.mlp.down_proj.weight",
            NORM,
            "signals.pii.payload.mean",
        ] {
            assert_eq!(hint(MODEL, name), Hint::Hot, "{name}");
        }
    }

    #[test]
    fn everything_else_is_evictable() {
        for (file, name) in [
            (MODEL, EMBEDDING),
            (MODEL, "model.visual.blocks.0.attn.qkv.bias"),
            (MODEL, "stage_one.ens_draws"),
            (MODEL, "stage_two.acceptability.weight"),
            (UPPER, "layers.12.mlp.down_proj.weight"),
            (POINTER, "log_scale"),
        ] {
            assert_eq!(hint(file, name), Hint::Evictable, "{file}: {name}");
        }
    }

    #[test]
    fn weights_without_the_embedding_table_give_none() {
        let arc = ArcWeights {
            model: vec![],
            upper: vec![],
            pointer: vec![],
        };
        assert_eq!(arc.embedding(), None);
    }

    #[test]
    fn only_the_model_file_has_hot_names() {
        // The upper layers' own prefix is not the model's.
        assert_eq!(
            hint(MODEL, "layers.12.mlp.down_proj.weight"),
            Hint::Evictable
        );
        // And a model-style name in another file is still Evictable.
        assert_eq!(
            hint(UPPER, "model.language_model.layers.0.mlp.up_proj.weight"),
            Hint::Evictable
        );
    }
}
