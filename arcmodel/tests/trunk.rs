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

use arcmodel::rope::cos_sin;
use arcmodel::{LAYERS, mixer, mixer_tapped, mlp};
use common::{EVERYTHING, IDS, Reference, compare, host, load_arc};

/// The names `mixer_tapped` gives a full attention layer's intermediates,
/// with the reference's names for them (saved for layer 3).
const FULL_ATTENTION_TAPS: [(&str, &str); 9] = [
    ("normed", "layers.3.normed"),
    ("q_normed", "dbg.full.q_normed"),
    ("k_normed", "dbg.full.k_normed"),
    ("v", "dbg.full.v"),
    ("q_rope", "dbg.full.q_rope"),
    ("k_rope", "dbg.full.k_rope"),
    ("attention", "dbg.full.attn"),
    ("gated", "dbg.full.gated"),
    ("mixer", "layers.3.mixer"),
];

/// The same for a linear attention layer (saved for layer 0). The reference
/// saves the log of the decay, so `exp:` takes its exponential.
const LINEAR_ATTENTION_TAPS: [(&str, &str); 11] = [
    ("normed", "layers.0.normed"),
    ("qkv_proj", "dbg.linear.qkv_proj"),
    ("query", "dbg.linear.query"),
    ("key", "dbg.linear.key"),
    ("value", "dbg.linear.value"),
    ("decay", "exp:dbg.linear.g"),
    ("beta", "dbg.linear.beta"),
    ("recurrence", "dbg.linear.recurrence"),
    ("z", "dbg.linear.z"),
    ("gated_norm", "dbg.linear.gated_norm"),
    ("mixer", "layers.0.mixer"),
];

/// Runs layer `layer`'s mixer half on the reference's input and compares
/// every intermediate named in `taps`, in order, then the half's output.
fn check_mixer_steps(layer: usize, taps: &[(&str, &str)]) {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = Reference::open();
    let x = reference.tensor(&format!("layers.{layer}.input"));
    let mut seen = Vec::new();
    let mid = mixer_tapped(&mut m, &arc, layer, &x, &mut |name, t| {
        let (_, want) = taps
            .iter()
            .find(|(tap, _)| *tap == name)
            .unwrap_or_else(|| panic!("unexpected tap {name}"));
        let label = format!("layer {layer} {name}");
        match want.strip_prefix("exp:") {
            Some(log) => {
                let (values, _) = reference.values(log);
                let values: Vec<f32> = values.into_iter().map(f32::exp).collect();
                compare(&label, &host(t), &values);
            }
            None => {
                reference.check(&label, t, want);
            }
        }
        seen.push(name.to_string());
    })
    .expect("mixer");
    let expected: Vec<&str> = taps.iter().map(|(tap, _)| *tap).collect();
    assert_eq!(seen, expected, "every intermediate was compared");
    reference.check(
        &format!("layer {layer} mixer half"),
        &mid,
        &format!("layers.{layer}.mid"),
    );
}

#[test]
#[ignore = "needs ARC 1.0's files and the reference; set ARC_DIR and ARC_REF"]
fn the_rotary_tables_match_the_reference() {
    let mut reference = Reference::open();
    let (cos, sin) = cos_sin(IDS.len());
    for (name, got) in [("dbg.cos", cos), ("dbg.sin", sin)] {
        let (want, _) = reference.values(name);
        compare(name, &got, &want);
        // Tighter than the usual limit: this is arithmetic on positions.
        let worst = got
            .iter()
            .zip(&want)
            .fold(0.0f32, |m, (g, w)| m.max((g - w).abs()));
        assert!(worst <= 2e-6, "{name}: {worst:e}");
    }
}

#[test]
#[ignore = "needs ARC 1.0's files and the reference; set ARC_DIR and ARC_REF"]
fn a_full_attention_layer_matches_the_reference_step_by_step() {
    check_mixer_steps(3, &FULL_ATTENTION_TAPS);
}

#[test]
#[ignore = "needs ARC 1.0's files and the reference; set ARC_DIR and ARC_REF"]
fn a_linear_attention_layer_matches_the_reference_step_by_step() {
    check_mixer_steps(0, &LINEAR_ATTENTION_TAPS);
}

#[test]
#[ignore = "needs ARC 1.0's files and the reference; set ARC_DIR and ARC_REF"]
fn every_mixer_half_matches_the_reference() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = Reference::open();
    for i in 0..LAYERS {
        let x = reference.tensor(&format!("layers.{i}.input"));
        let mid = mixer(&mut m, &arc, i, &x).expect("mixer");
        reference.check(
            &format!("layer {i} mixer half"),
            &mid,
            &format!("layers.{i}.mid"),
        );
    }
}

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
