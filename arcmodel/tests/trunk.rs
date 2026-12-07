//! ARC's trunk against `transformers`, on the real weights. Needs a GPU, the
//! files of release `20261111` and the output of `tools/arc_reference.py`, so
//! everything here is ignored by default. Run it with:
//!
//! ```sh
//! ARC_DIR=$HOME/models/arc-1.0-20261111 \
//! ARC_REF=$HOME/models/arc-ref/trunk.safetensors \
//!   cargo test --release -p arcmodel --test trunk -- --ignored --nocapture --test-threads=1
//! ```

mod common;

use arcmodel::{LAYERS, mlp};
use common::{EVERYTHING, Reference, load_arc};

#[test]
#[ignore = "needs ARC 1.0's files and the reference; set ARC_DIR and ARC_REF"]
fn every_mlp_half_matches_the_reference() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = Reference::open();
    for i in 0..LAYERS {
        // Layer i's second half, from the reference's input + mixer.
        let mid = reference.tensor(&format!("layers.{i}.mid"));
        let got = mlp(&mut m, &arc, i, &mid).expect("mlp");
        reference.check(
            &format!("layer {i} mlp half"),
            &got,
            &format!("layers.{i}.output"),
        );
    }
}
