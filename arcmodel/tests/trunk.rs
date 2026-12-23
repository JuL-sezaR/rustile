//! ARC's trunk against `transformers`, on the real weights. Needs a GPU, the
//! files of release `20261111` and the outputs of `tools/arc_reference.py`
//! (`ARC_LONG` is the one of its `--long` form), so everything here is ignored
//! by default. Run it with:
//!
//! ```sh
//! ARC_DIR=$HOME/models/arc-1.0-20261111 \
//! ARC_REF=$HOME/models/arc-ref/trunk.safetensors \
//! ARC_LONG=$HOME/models/arc-ref/long.safetensors \
//!   cargo test --release -p arcmodel --test trunk -- --ignored --nocapture --test-threads=1
//! ```

mod common;

use arcmodel::rope::cos_sin;
use arcmodel::{
    EPS, Embedding, HIDDEN, LAYERS, MAX_TOKENS, ModelError, embed, layer, mixer, mixer_tapped, mlp,
    trunk, trunk_with,
};
use common::{
    EVERYTHING, IDS, PREFETCH_DEPTH, Reference, assert_plan_followed, compare, host, ids_repeated,
    load_arc, load_arc_with,
};
use cutile::half::bf16;
use tiermem::{Config, Manager, Policy, TensorId};
use tilekernels::rmsnorm_zero_centered;
use weights::arc::{ArcWeights, MODEL, NORM};

/// The final norm's weight.
fn norm_id(arc: &ArcWeights) -> TensorId {
    arc.find(MODEL, NORM).and_then(|t| t.id).expect("the norm")
}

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
    let (cos, sin) = cos_sin(IDS.len()).expect("tables");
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

/// The step b test budget: too small to keep the embedding table beside the
/// lower layers, so a request evicts and reloads.
const TIGHT: usize = 768 << 20;

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

#[test]
#[ignore = "needs ARC 1.0's files and the reference; set ARC_DIR and ARC_REF"]
fn every_layer_and_the_whole_trunk_match_the_reference() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = Reference::open();
    let embedded = embed(&mut m, &arc, &IDS).expect("embed");
    // BF16 to F32 is exact.
    assert_eq!(bits(&host(&embedded)), bits(&reference.values("embed").0));
    // Each layer on the reference's input, so errors do not add up.
    for i in 0..LAYERS {
        let x = reference.tensor(&format!("layers.{i}.input"));
        let y = layer(&mut m, &arc, i, &x).expect("layer");
        reference.check(&format!("layer {i}"), &y, &format!("layers.{i}.output"));
    }
    // Then all of it chained, from the ids.
    let y = trunk(&mut m, &arc, &IDS).expect("trunk");
    reference.check("trunk from ids", &y, "norm");
}

/// [`trunk`] builds the rotary tables once for the pass, [`layer`] builds its
/// own; the two have to give the same bits. 65 tokens are two blocks of the
/// kernels.
#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn the_trunk_gives_the_bits_of_its_layers_run_one_by_one() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let ids = ids_repeated(65);
    let mut x = embed(&mut m, &arc, &ids).expect("embed");
    for i in 0..LAYERS {
        x = layer(&mut m, &arc, i, &x).expect("layer");
    }
    let norm = norm_id(&arc);
    m.ensure_resident(&[norm]).expect("resident");
    let w = m.tensor::<bf16>(norm).expect("the norm's tensor");
    let want = bits(&host(&rmsnorm_zero_centered(&x, w, EPS).expect("norm")));
    let got = bits(&host(&trunk(&mut m, &arc, &ids).expect("trunk")));
    assert!(got == want, "trunk differs from its layers run one by one");
}

/// Runs the trunk on `ids` with room for everything, then twice at [`TIGHT`],
/// and requires the same bits from a budget that did force evictions.
fn check_tight_budget(ids: &[i32]) {
    let (mut roomy, arc) = load_arc(EVERYTHING);
    let want = bits(&host(&trunk(&mut roomy, &arc, ids).expect("trunk")));
    assert_eq!(roomy.stats().evictions, 0);
    drop(roomy);

    let (mut m, arc) = load_arc(TIGHT);
    // Twice: the second request finds the embedding table evicted and has to
    // push resident layers out to bring it back.
    for request in 1..=2 {
        let got = bits(&host(&trunk(&mut m, &arc, ids).expect("trunk")));
        assert!(got == want, "request {request} differs from the roomy run");
        let s = m.stats();
        println!(
            "after request {request}: evictions {}, clean {}, reloads {}, \
             bytes_to_device {}, bytes_to_host {}, peak_resident_bytes {}",
            s.evictions,
            s.clean_evictions,
            s.reloads,
            s.bytes_to_device,
            s.bytes_to_host,
            s.peak_resident_bytes
        );
    }
    let s = m.stats();
    assert!(s.evictions > 0, "the budget did not force an eviction");
    assert_eq!(s.clean_evictions, s.evictions);
    assert_eq!(s.bytes_to_host, 0, "every eviction reused the host copy");
    assert!(s.peak_resident_bytes <= TIGHT, "{}", s.peak_resident_bytes);
}

#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn a_tight_budget_gives_the_same_bits_as_room_for_everything() {
    check_tight_budget(&IDS);
}

#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn a_tight_budget_gives_the_same_bits_at_512_tokens() {
    check_tight_budget(&ids_repeated(512));
}

/// A budget above the largest layer (41.1 MiB) and far below the embedding
/// table (485 MiB).
const HOST_ROWS_BUDGET: usize = 64 << 20;

#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn host_rows_give_the_bits_of_the_device_table_and_never_make_it_resident() {
    for ids in [IDS.to_vec(), ids_repeated(321)] {
        let (mut roomy, arc) = load_arc(EVERYTHING);
        let want = bits(&host(&trunk(&mut roomy, &arc, &ids).expect("trunk")));
        drop(roomy);

        let (mut m, arc) = load_arc(HOST_ROWS_BUDGET);
        let table = arc.embedding().expect("the table");
        // Twice: the second request must not find the table either.
        for request in 1..=2 {
            let out = trunk_with(&mut m, &arc, &ids, Embedding::HostRows).expect("trunk_with");
            assert!(
                bits(&host(&out)) == want,
                "{} tokens, request {request}: differs from the device table",
                ids.len()
            );
            assert!(!m.is_resident(table), "the table was made resident");
            assert_eq!(m.expected_accesses(), 0, "a pass left its plan");
        }
        let peak = m.stats().peak_resident_bytes;
        println!("{} tokens: peak resident {peak} bytes", ids.len());
        assert!(peak <= HOST_ROWS_BUDGET, "{peak}");
    }
}

#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn host_rows_without_a_host_copy_is_an_error_not_a_fallback() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let table = arc.embedding().expect("the table");
    // Writing to the table drops its host copy.
    m.ensure_resident(&[table]).unwrap();
    m.tensor_mut::<bf16>(table).unwrap();
    match trunk_with(&mut m, &arc, &IDS, Embedding::HostRows) {
        Err(ModelError::Input(why)) => assert!(why.contains("Embedding::Device"), "{why}"),
        other => panic!("expected ModelError::Input, got {:?}", other.map(|_| ())),
    }
    assert_eq!(m.expected_accesses(), 0);
    // The device way still works.
    trunk_with(&mut m, &arc, &IDS, Embedding::Device).expect("device");
}

#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn the_trunk_leaves_no_access_plan_behind() {
    // 400 MiB is below the embedding table, so the first stage fails.
    let (mut m, arc) = load_arc(400 << 20);
    for _ in 0..2 {
        assert!(trunk(&mut m, &arc, &IDS).is_err());
        assert_eq!(m.expected_accesses(), 0, "a failed pass left its plan");
    }
    drop(m);

    // A plan the caller declared does not survive the pass either.
    let (mut m, arc) = load_arc(EVERYTHING);
    m.expect_accesses(&arc.layer(0)).unwrap();
    trunk(&mut m, &arc, &IDS).expect("trunk");
    assert_eq!(m.expected_accesses(), 0);
}

/// A new manager with room for everything and automatic prefetch.
fn load_arc_prefetching() -> (Manager, ArcWeights) {
    load_arc_with(Config {
        prefetch_depth: PREFETCH_DEPTH,
        ..Config::new(EVERYTHING, Policy::EvictLookahead)
    })
}

/// The bits do not depend on the plan, so a plan that differs from the pass
/// would only show as a slower one. This looks at what was prefetched.
#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn the_trunk_prefetches_its_weights_in_the_order_it_uses_them() {
    let (mut m, arc) = load_arc_prefetching();
    trunk(&mut m, &arc, &IDS).expect("trunk");
    let mut order = vec![arc.embedding().expect("the table")];
    order.extend((0..LAYERS).flat_map(|i| arc.layer(i)));
    order.push(norm_id(&arc));
    assert_plan_followed(&m, &order, 1);
}

/// What the trace can show is that the table is neither prefetched nor brought
/// to the device. A table declared ahead of layer 0 would not show: asking for
/// layer 0 drops the declarations before it.
#[test]
#[ignore = "needs ARC 1.0's files; set ARC_DIR"]
fn the_trunk_with_host_rows_never_declares_the_table() {
    let (mut m, arc) = load_arc_prefetching();
    trunk_with(&mut m, &arc, &IDS, Embedding::HostRows).expect("trunk_with");
    let mut order: Vec<TensorId> = (0..LAYERS).flat_map(|i| arc.layer(i)).collect();
    order.push(norm_id(&arc));
    assert_plan_followed(&m, &order, arc.layer(0).len());
}

#[test]
#[ignore = "needs ARC 1.0's files and the reference; set ARC_DIR and ARC_REF"]
fn the_longest_sequence_runs_and_its_first_tokens_still_match() {
    // The model is causal, so tokens after the reference's 23 must not change
    // their rows.
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = Reference::open();
    let mut ids = ids_repeated(MAX_TOKENS);
    let y = trunk(&mut m, &arc, &ids).expect("trunk");
    assert_eq!(y.shape(), [MAX_TOKENS as i32, HIDDEN as i32]);
    let got = host(&y);
    assert!(got.iter().all(|v| v.is_finite()));
    let (want, _) = reference.values("norm");
    compare(
        &format!("the first 23 rows of {MAX_TOKENS} tokens"),
        &got[..want.len()],
        &want,
    );

    ids.push(1);
    assert!(matches!(
        trunk(&mut m, &arc, &ids),
        Err(ModelError::Input(_))
    ));
}

/// The trunk on one of the sequences of `$ARC_LONG`, every row of its final
/// norm against the reference's.
fn check_long(name: &str, tokens: usize) {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference =
        Reference::open_unchecked("ARC_LONG", "the file tools/arc_reference.py --long wrote");
    let ids = reference.token_ids(&format!("{name}.ids"));
    assert_eq!(ids.len(), tokens, "the long reference has other sequences");
    let y = trunk(&mut m, &arc, &ids).expect("trunk");
    reference.check(
        &format!("trunk at {tokens} tokens"),
        &y,
        &format!("{name}.norm"),
    );
}

/// The longest golden request.
#[test]
#[ignore = "needs ARC 1.0's files and the long reference; set ARC_DIR and ARC_LONG"]
fn the_trunk_matches_the_reference_at_321_tokens() {
    check_long("turns", 321);
}

/// The 23 ids repeated.
#[test]
#[ignore = "needs ARC 1.0's files and the long reference; set ARC_DIR and ARC_LONG"]
fn the_trunk_matches_the_reference_at_512_tokens() {
    check_long("repeated", 512);
}
