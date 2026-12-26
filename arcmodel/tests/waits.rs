//! Decoder layers and the trunk on ARC's weights, run three ways and compared
//! bit for bit: with outputs filled with zeros and a wait after every step, as
//! production does, and with outputs filled with NaN. All three run the
//! present code; see `tilekernels/tests/queue.rs` for what that shows and what
//! it does not.
//!
//! Needs a GPU and `ARC_DIR`; no reference file.

mod common;

use arcmodel::{Embedding, LAYERS, embed, layer, mixer, mixer_tapped, mlp, trunk_with};
use common::{EVERYTHING, host, ids_repeated, load_arc};
use cutile::prelude::Tensor;
use tilekernels::testing::{filled_outputs, nan_marked, queue_waits, zeroed_and_waited};

fn bits(t: &Tensor<f32>) -> Vec<u32> {
    host(t).into_iter().map(f32::to_bits).collect()
}

/// Runs `run` the three ways and checks that they give the same bits. Returns
/// the queue waits of the production run.
fn same_three_ways(label: &str, mut run: impl FnMut() -> Vec<u32>) -> usize {
    let stepped = {
        let _mode = zeroed_and_waited();
        run()
    };
    let before = queue_waits();
    let new = run();
    let waits = queue_waits() - before;
    let filled = filled_outputs();
    let marked = {
        let _mode = nan_marked();
        run()
    };
    assert!(
        filled_outputs() > filled,
        "{label}: no output was filled with NaN"
    );
    let first = |other: &[u32]| stepped.iter().zip(other).position(|(a, b)| a != b);
    assert_eq!(stepped.len(), new.len(), "{label}");
    assert_eq!(
        first(&new),
        None,
        "{label}: production differs from zeroed and waited"
    );
    assert_eq!(first(&marked), None, "{label}: an element was not stored");
    waits
}

/// Layer 0 has linear attention and layer 3 full attention.
#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn a_layer_gives_the_same_bits_three_ways_and_waits_once() {
    let (mut m, arc) = load_arc(EVERYTHING);
    // 65: one token in the sequence kernels' second block.
    let x = embed(&mut m, &arc, &ids_repeated(65)).expect("embed");
    for i in [0, 3] {
        let waits = same_three_ways(&format!("layer {i} mixer"), || {
            bits(&mixer(&mut m, &arc, i, &x).expect("mixer"))
        });
        assert_eq!(waits, 1, "layer {i} mixer");
        let waits = same_three_ways(&format!("layer {i} mlp"), || {
            bits(&mlp(&mut m, &arc, i, &x).expect("mlp"))
        });
        assert_eq!(waits, 1, "layer {i} mlp");
        let waits = same_three_ways(&format!("layer {i}"), || {
            bits(&layer(&mut m, &arc, i, &x).expect("layer"))
        });
        assert_eq!(waits, 1, "layer {i}");
    }
}

/// The tapped path waits before each tap, and the tap reads the same bits in
/// all three runs.
#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn a_tap_reads_every_intermediate_and_the_output_is_the_untapped_one() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let x = embed(&mut m, &arc, &ids_repeated(65)).expect("embed");
    for i in [0, 3] {
        let mut taps = 0;
        let mut output = Vec::new();
        let waits = same_three_ways(&format!("layer {i} tapped"), || {
            let mut seen = Vec::new();
            taps = 0;
            let out = mixer_tapped(&mut m, &arc, i, &x, &mut |_, t| {
                taps += 1;
                seen.extend(bits(t));
            })
            .expect("mixer");
            output = bits(&out);
            seen.extend(&output);
            seen
        });
        assert_eq!(waits, taps + 1, "layer {i}: one wait a tap and the last");
        let untapped = bits(&mixer(&mut m, &arc, i, &x).expect("mixer"));
        assert_eq!(output, untapped, "layer {i}: tapped against untapped");
    }
}

#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn the_trunk_gives_the_same_bits_three_ways() {
    let (mut m, arc) = load_arc(EVERYTHING);
    for tokens in [23, 65] {
        let ids = ids_repeated(tokens);
        for from in [Embedding::Device, Embedding::HostRows] {
            let waits = same_three_ways(&format!("trunk {tokens} {from:?}"), || {
                bits(&trunk_with(&mut m, &arc, &ids, from).expect("trunk"))
            });
            // One a layer and one for the final norm, and one more where the
            // gathered embedding's memory is allocated.
            let embedding = usize::from(from == Embedding::Device);
            assert_eq!(waits, LAYERS + 1 + embedding, "{tokens} {from:?}");
        }
    }
}
