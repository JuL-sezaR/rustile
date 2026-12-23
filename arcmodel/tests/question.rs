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

use arcmodel::{
    Answer, DEPTH, Embedding, LAYERS, Question, QuestionKind, embed, layer, question, question_with,
};
use common::{
    EVERYTHING, PREFETCH_DEPTH, Reference, assert_plan_followed, load_arc, load_arc_with,
};
use tiermem::{Config, Manager, Policy, TensorId};
use weights::arc::{ArcWeights, MODEL, NORM, POINTER};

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

/// The reference's rows: four conversations, three questions each, 57 to 368
/// tokens.
const ROWS: usize = 12;
/// The largest difference of a logit from the reference's, over that logit's
/// magnitude.
const LOGIT_LIMIT: f64 = 1e-4;
/// The largest difference of a probability from the reference's.
const PROBABILITY_LIMIT: f64 = 1e-4;
/// A budget that holds the embedding table (485 MiB) and little else, so a
/// pass has to evict.
const TIGHT: usize = 600 << 20;

/// One question of the reference and its answer there.
struct Row {
    ids: Vec<i32>,
    options: Vec<usize>,
    kind: QuestionKind,
    logits: Vec<f64>,
    probabilities: Vec<f64>,
}

fn rows(reference: &mut Reference) -> Vec<Row> {
    assert!(
        !reference.has(&format!("row{ROWS}.ids")),
        "the question file has other rows"
    );
    (0..ROWS)
        .map(|i| {
            let name = |part: &str| format!("row{i}.{part}");
            let kind = match reference.i64s(&name("kind"))[..] {
                [0] => QuestionKind::Noul,
                [1] => QuestionKind::Choice,
                [2] => QuestionKind::Score,
                ref other => panic!("row {i}: no kind {other:?}"),
            };
            Row {
                ids: reference.token_ids(&name("ids")),
                options: reference
                    .i64s(&name("options"))
                    .into_iter()
                    .map(|o| usize::try_from(o).expect("an offset"))
                    .collect(),
                kind,
                logits: reference.f64s(&name("logits")),
                probabilities: reference.f64s(&name("probabilities")),
            }
        })
        .collect()
}

fn ask(m: &mut Manager, arc: &ArcWeights, row: &Row) -> Answer {
    let q = Question {
        ids: &row.ids,
        options: &row.options,
        kind: row.kind,
    };
    let answer = question(m, arc, &q).expect("question");
    assert_eq!(m.expected_accesses(), 0, "a pass left its plan");
    answer
}

/// The index of the largest value.
fn top(values: &[f64]) -> usize {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("a question has options")
        .0
}

#[test]
#[ignore = "needs ARC 1.0's files and the question reference; set ARC_DIR and ARC_QUESTION"]
fn every_question_matches_the_reference() {
    let rows = rows(&mut reference());
    let (mut m, arc) = load_arc(EVERYTHING);
    let (mut worst_logit, mut worst_probability) = (0.0f64, 0.0f64);
    let mut other_top = vec![];
    for (i, row) in rows.iter().enumerate() {
        let got = ask(&mut m, &arc, row);
        assert_eq!(got.logits.len(), row.logits.len(), "row {i}");
        assert_eq!(got.probabilities.len(), row.probabilities.len(), "row {i}");
        let (mut logit, mut probability) = (0.0f64, 0.0f64);
        for (g, w) in got.logits.iter().zip(&row.logits) {
            assert!(g.is_finite(), "row {i}: logit {g}");
            logit = logit.max((g - w).abs() / w.abs());
        }
        for (g, w) in got.probabilities.iter().zip(&row.probabilities) {
            assert!(g.is_finite(), "row {i}: probability {g}");
            probability = probability.max((g - w).abs());
        }
        if top(&got.probabilities) != top(&row.probabilities) {
            other_top.push(i);
        }
        let smallest = row.logits.iter().fold(f64::INFINITY, |a, l| a.min(l.abs()));
        println!(
            "row {i:2} {:6?} {} tokens: logits {logit:.2e} relative (smallest {smallest:.3}), \
             probabilities {probability:.2e} absolute, top option {}",
            row.kind,
            row.ids.len(),
            top(&got.probabilities)
        );
        worst_logit = worst_logit.max(logit);
        worst_probability = worst_probability.max(probability);
    }
    println!(
        "largest over {ROWS} rows: logits {worst_logit:.2e} relative (limit {LOGIT_LIMIT:e}), \
         probabilities {worst_probability:.2e} absolute (limit {PROBABILITY_LIMIT:e})"
    );
    assert!(worst_logit <= LOGIT_LIMIT, "logits: {worst_logit:.3e}");
    assert!(
        worst_probability <= PROBABILITY_LIMIT,
        "probabilities: {worst_probability:.3e}"
    );
    assert_eq!(other_top, [] as [usize; 0], "rows with another top option");
}

/// The bits of an answer.
fn bits(a: &Answer) -> Vec<u64> {
    a.logits
        .iter()
        .chain(&a.probabilities)
        .map(|v| v.to_bits())
        .collect()
}

#[test]
#[ignore = "needs ARC 1.0's files and the question reference; set ARC_DIR and ARC_QUESTION"]
fn a_tight_budget_gives_the_same_bits_as_room_for_everything() {
    let rows = rows(&mut reference());
    // A short question and the longest one.
    let requests = [&rows[1], &rows[11]];

    let (mut roomy, arc) = load_arc(EVERYTHING);
    let want: Vec<_> = requests
        .iter()
        .map(|row| bits(&ask(&mut roomy, &arc, row)))
        .collect();
    assert_eq!(roomy.stats().evictions, 0);
    drop(roomy);

    let (mut m, arc) = load_arc(TIGHT);
    // The second request finds the embedding table evicted and has to push
    // resident layers out to bring it back.
    for (n, (row, want)) in requests.iter().zip(&want).enumerate() {
        let got = bits(&ask(&mut m, &arc, row));
        assert!(got == *want, "request {} differs from the roomy run", n + 1);
        let s = m.stats();
        println!(
            "after request {}: evictions {}, clean {}, reloads {}, bytes_to_device {}, \
             bytes_to_host {}, peak_resident_bytes {}",
            n + 1,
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
#[ignore = "needs ARC 1.0's files and the question reference; set ARC_DIR and ARC_QUESTION"]
fn host_rows_give_the_bits_of_the_device_table_for_a_question() {
    let rows = rows(&mut reference());
    // A short question and the longest one.
    let requests = [&rows[1], &rows[11]];

    let (mut roomy, arc) = load_arc(EVERYTHING);
    let want: Vec<_> = requests
        .iter()
        .map(|row| bits(&ask(&mut roomy, &arc, row)))
        .collect();
    drop(roomy);

    // Above the largest layer, far below the table (485 MiB).
    let budget = 128 << 20;
    let (mut m, arc) = load_arc(budget);
    let table = arc.embedding().expect("the table");
    for (n, (row, want)) in requests.iter().zip(&want).enumerate() {
        let q = Question {
            ids: &row.ids,
            options: &row.options,
            kind: row.kind,
        };
        let answer = question_with(&mut m, &arc, &q, Embedding::HostRows).expect("question_with");
        assert!(bits(&answer) == *want, "request {} differs", n + 1);
        assert!(!m.is_resident(table), "the table was made resident");
        assert_eq!(m.expected_accesses(), 0, "a pass left its plan");
    }
    let peak = m.stats().peak_resident_bytes;
    println!("peak resident {peak} bytes");
    assert!(peak <= budget, "{peak}");
}

#[test]
#[ignore = "needs ARC 1.0's files and the question reference; set ARC_DIR and ARC_QUESTION"]
fn the_question_prefetches_its_weights_in_the_order_it_uses_them() {
    let rows = rows(&mut reference());
    let (mut m, arc) = load_arc_with(Config {
        prefetch_depth: PREFETCH_DEPTH,
        ..Config::new(EVERYTHING, Policy::EvictLookahead)
    });
    ask(&mut m, &arc, &rows[1]);
    let named = |file: &str, name: &str| -> TensorId {
        arc.find(file, name)
            .and_then(|t| t.id)
            .unwrap_or_else(|| panic!("no tensor {name}"))
    };
    let mut order = vec![arc.embedding().expect("the table")];
    order.extend((0..DEPTH).flat_map(|i| arc.layer(i)));
    order.push(named(MODEL, NORM));
    order.extend(["q.weight", "k.weight", "log_scale"].map(|name| named(POINTER, name)));
    assert_plan_followed(&m, &order, 1);
}
