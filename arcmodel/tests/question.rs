//! The question head's part of ARC against `transformers`, on the real
//! weights. Needs a GPU, the files of release `20261111` and the output of
//! `tools/arc_reference.py --question`, so everything here is ignored by
//! default. Run it with:
//!
//! ```sh
//! ARC_DIR=$HOME/models/arc-1.0-20261111 \
//! ARC_QUESTION=$HOME/models/arc-ref/question.safetensors \
//!   cargo test --release -p arcmodel --test question -- --ignored --nocapture --test-threads=1
//! ```

mod common;

use arcmodel::{DEPTH, LAYERS, embed, layer};
use common::{EVERYTHING, Reference, load_arc};

/// The row of the reference whose upper layers are saved.
const ROW: &str = "row1";
/// Its tokens: more than one block of the kernels.
const ROW_TOKENS: usize = 69;

fn reference() -> Reference {
    Reference::open_unchecked(
        "ARC_QUESTION",
        "the file tools/arc_reference.py --question wrote",
    )
}

/// Each upper layer on the reference's input, so errors do not add up.
#[test]
#[ignore = "needs ARC 1.0's files and the question reference; set ARC_DIR and ARC_QUESTION"]
fn every_upper_layer_matches_the_reference() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = reference();
    for i in LAYERS..DEPTH {
        let x = reference.tensor(&format!("{ROW}.layers.{i}.input"));
        assert_eq!(x.shape()[0] as usize, ROW_TOKENS);
        let y = layer(&mut m, &arc, i, &x).expect("layer");
        reference.check(
            &format!("layer {i}"),
            &y,
            &format!("{ROW}.layers.{i}.output"),
        );
    }
}

/// All 24 layers from the row's ids: the lower ones hand the upper ones what
/// they got in the reference (layer 11's output before the norm), and the
/// errors of the whole stack stay under the limit.
#[test]
#[ignore = "needs ARC 1.0's files and the question reference; set ARC_DIR and ARC_QUESTION"]
fn all_24_layers_chained_from_the_ids_match_the_reference() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = reference();
    let ids = reference.token_ids(&format!("{ROW}.ids"));
    assert_eq!(ids.len(), ROW_TOKENS);
    let mut x = embed(&mut m, &arc, &ids).expect("embed");
    for i in 0..DEPTH {
        if i == LAYERS {
            reference.check(
                "layers 0 to 11 chained",
                &x,
                &format!("{ROW}.layers.{LAYERS}.input"),
            );
        }
        x = layer(&mut m, &arc, i, &x).expect("layer");
    }
    reference.check(
        "all 24 layers chained",
        &x,
        &format!("{ROW}.layers.{}.output", DEPTH - 1),
    );
}
