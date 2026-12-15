//! ARC's signal heads on the real weights, on the golden requests of at most
//! 64 tokens. Needs a GPU, the files of release `20261111` and the output of
//! `tools/arc_reference.py --signals`, so it is ignored by default. Run it
//! with:
//!
//! ```sh
//! ARC_DIR=$HOME/models/arc-1.0-20261111 \
//! ARC_SIGNALS=$HOME/models/arc-ref/signals.safetensors \
//!   cargo test --release -p arcmodel --test signals -- --ignored --nocapture --test-threads=1
//! ```
//!
//! Two comparisons, both on probabilities:
//!
//! - with `ours`: the reference's own heads, in F64, on `transformers`' trunk
//!   output. This tests rustile's code. The limit is 1e-4.
//! - with `golden`: Rayline's published probabilities. This tests the model as
//!   a whole *and* the activation between the heads' layers, which Rayline
//!   does not publish: ReLU is inferred from these same numbers
//!   (`docs/design/arc-forward.md`), so a good fit here is the inference
//!   agreeing with itself, not an independent confirmation.

mod common;

use arcmodel::{HIDDEN, Signals, signals, trunk};
use common::{EVERYTHING, Reference, compare, host, load_arc};
use tilekernels::tiles::MAX_SEQUENCE;

/// The heads, in the order of the file's tensor names.
const HEADS: [&str; 3] = ["pii.payload", "topic.domain", "topic.operation"];

/// The largest difference from the reference's own F64 heads.
const OURS_LIMIT: f64 = 1e-4;
/// The largest and the mean difference from the published probabilities. The
/// reference's own heads give 0.0254 and 0.0012 on these rows.
const GOLDEN_LARGEST_LIMIT: f64 = 0.04;
const GOLDEN_MEAN_LIMIT: f64 = 0.003;

/// Of the 26 golden requests, the ones of at most [`MAX_SEQUENCE`] tokens.
const SHORT_ROWS: usize = 20;

fn head<'a>(s: &'a Signals, name: &str) -> &'a [f64] {
    match name {
        "pii.payload" => &s.pii_payload,
        "topic.domain" => &s.topic_domain,
        "topic.operation" => &s.topic_operation,
        other => panic!("no head {other}"),
    }
}

/// The index of the largest probability.
fn top(p: &[f64]) -> usize {
    p.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("a head has classes")
        .0
}

#[test]
#[ignore = "needs a GPU, ARC's files and the signals reference"]
fn the_signal_heads_match_the_reference_and_the_published_results_on_short_requests() {
    let (mut m, arc) = load_arc(EVERYTHING);
    let mut reference = Reference::open_unchecked(
        "ARC_SIGNALS",
        "the file tools/arc_reference.py --signals wrote",
    );
    let mut used = 0;
    let (mut vs_ours, mut vs_golden, mut sum, mut count) = (0.0f64, 0.0f64, 0.0f64, 0usize);
    let mut same_top = 0;
    for i in 0.. {
        if !reference.has(&format!("row{i}.ids")) {
            break;
        }
        let ids: Vec<i32> = reference
            .i64s(&format!("row{i}.ids"))
            .into_iter()
            .map(|id| i32::try_from(id).expect("a token id"))
            .collect();
        if ids.len() > MAX_SEQUENCE {
            continue;
        }
        used += 1;
        let last = ids.len() - 1;
        let normed = trunk(&mut m, &arc, &ids).expect("trunk");
        // The trunk's last row against the reference's, so that a
        // failure below can be told from a failure of the trunk.
        let want = reference.values(&format!("row{i}.norm")).0;
        compare(
            &format!("row {i} ({} tokens) norm", ids.len()),
            &host(&normed)[last * HIDDEN..],
            &want,
        );
        let got = signals(&mut m, &arc, &normed, last).expect("signals");

        let (mut row_ours, mut row_golden) = (0.0f64, 0.0f64);
        for name in HEADS {
            let ours = reference.f64s(&format!("row{i}.ours.{name}"));
            let golden = reference.f64s(&format!("row{i}.golden.{name}"));
            let p = head(&got, name);
            assert_eq!(p.len(), golden.len(), "row {i} {name}: classes");
            assert_eq!(p.len(), ours.len(), "row {i} {name}: classes");
            for ((&p, &o), &g) in p.iter().zip(&ours).zip(&golden) {
                assert!(
                    p.is_finite() && (0.0..=1.0).contains(&p),
                    "row {i} {name}: {p}"
                );
                row_ours = row_ours.max((p - o).abs());
                row_golden = row_golden.max((p - g).abs());
                sum += (p - g).abs();
                count += 1;
            }
            same_top += usize::from(top(p) == top(&golden));
        }
        println!(
            "row {i}: largest difference from ours {row_ours:.2e}, from golden {row_golden:.4}"
        );
        vs_ours = vs_ours.max(row_ours);
        vs_golden = vs_golden.max(row_golden);
    }
    let mean = sum / count as f64;
    println!(
        "{used} requests, {count} probabilities:\n  \
         largest difference from the reference's heads {vs_ours:.2e} (limit {OURS_LIMIT:e})\n  \
         largest difference from the published results {vs_golden:.4} (limit {GOLDEN_LARGEST_LIMIT}), \
         mean {mean:.4} (limit {GOLDEN_MEAN_LIMIT})\n  \
         the most likely class is the published one in {same_top} of {} head outputs",
        used * HEADS.len()
    );
    assert_eq!(used, SHORT_ROWS, "the signals file has other requests");
    assert!(
        vs_ours <= OURS_LIMIT,
        "the heads differ from the reference by {vs_ours:.2e}, above {OURS_LIMIT:e}"
    );
    assert!(
        vs_golden <= GOLDEN_LARGEST_LIMIT,
        "the largest difference from the published results is {vs_golden:.4}"
    );
    assert!(
        mean <= GOLDEN_MEAN_LIMIT,
        "the mean difference from the published results is {mean:.4}"
    );
}
