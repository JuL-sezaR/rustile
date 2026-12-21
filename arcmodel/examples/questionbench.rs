//! Step d of milestone 2 for ARC's question head: how long one question takes
//! when the weights do not fit in the budget.
//!
//!   ARC_DIR=$HOME/models/arc-1.0-20261111 \
//!   cargo run --release -p arcmodel --example questionbench -- \
//!       [--embedding device|host-rows] [--tokens N] [--runs N] [--warmup N]
//!
//! **Scope: the whole question path**, that is `arcmodel::question` as a caller
//! runs it: the embedding, decoder layers 0 to 23, the final norm and the
//! pointer head. It is not the whole model (the signal heads, the routing heads
//! and the vision tower do not run), and its numbers do not belong in a table
//! with `trunkbench`'s, which are of the trunk alone.
//!
//! The working set is about 1437 MiB of weights, with budgets of 1536 MiB
//! (everything fits), 768 (about half) and 512. There is no quarter: the
//! embedding table alone is 485 MiB and moves whole.
//!
//! `--embedding host-rows` reads the embedding rows from the table's copy in
//! host memory instead of making the table resident, so the table is never in
//! the budget: the working set is about 952 MiB and the budgets are 1024 MiB
//! (everything fits), 480 and 240 (about half and a quarter). The first line
//! says so. The default, `device`, is what the other numbers were measured with.
//!
//! The input is `--tokens` ids (the tests' 23, repeated; at least 4) as a
//! choice question whose three options end at the three tokens before the last
//! one, which is the query. It is not a rendered question, so the answer means
//! nothing: only its bits are compared.
//!
//! The configurations, the warmup, the bit check and the exit status are
//! `trunkbench`'s: each configuration is a new `Manager` that loads the
//! weights, runs `--warmup` questions untimed and then `--runs` timed ones, and
//! each timed answer is compared bit for bit with the run that fits, outside
//! the timer; any difference is printed and the exit status is 1.
//!
//! Needs a GPU, the three weight files of release `20261111` in `ARC_DIR`, and
//! about 2 GiB of page-locked host memory.

mod common;

use std::error::Error;
use std::path::Path;
use std::process::ExitCode;

use arcmodel::{Answer, Embedding, MAX_TOKENS, Question, QuestionKind, question_with};
use common::{Measured, Setup, arc_dir, check_counts, exit_code, ids, manager, number, value};
use weights::arc;

const USAGE: &str =
    "usage: questionbench [--embedding device|host-rows] [--tokens N] [--runs N] [--warmup N]";

/// The first line of the output: what the numbers are numbers of.
const SCOPE: &str = "SCOPE: whole question path (embedding, layers 0-23, norm, pointer)";

/// The same with the embedding rows read on the host.
const SCOPE_HOST_ROWS: &str =
    "SCOPE: whole question path (embedding rows read on the host, layers 0-23, norm, pointer)";

/// The budgets in MiB; the first holds the whole working set.
const BUDGETS_MIB: [usize; 3] = [1536, 768, 512];

/// The budgets when the table is not in the budget (about 952 MiB of weights).
const HOST_ROWS_BUDGETS_MIB: [usize; 3] = [1024, 480, 240];

fn scope(embedding: Embedding) -> &'static str {
    match embedding {
        Embedding::Device => SCOPE,
        Embedding::HostRows => SCOPE_HOST_ROWS,
    }
}

/// The fewest tokens: the three options and the query after them.
const MIN_TOKENS: usize = 4;

#[derive(Debug, PartialEq)]
struct Args {
    embedding: Embedding,
    tokens: usize,
    runs: usize,
    warmup: usize,
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    let mut out = Args {
        embedding: Embedding::Device,
        tokens: 64,
        runs: 20,
        warmup: 3,
    };
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--embedding" => {
                out.embedding = match value(&mut it, "--embedding")?.as_str() {
                    "device" => Embedding::Device,
                    "host-rows" => Embedding::HostRows,
                    other => {
                        return Err(format!(
                            "--embedding needs device or host-rows, not {other:?}"
                        ));
                    }
                }
            }
            "--tokens" => out.tokens = number(&mut it, "--tokens")?,
            "--runs" => out.runs = number(&mut it, "--runs")?,
            "--warmup" => out.warmup = number(&mut it, "--warmup")?,
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if out.tokens < MIN_TOKENS {
        return Err(format!("--tokens needs at least {MIN_TOKENS}"));
    }
    // `question` would refuse it too, but only after the weights are loaded.
    if out.tokens > MAX_TOKENS {
        return Err(format!("--tokens takes at most {MAX_TOKENS}"));
    }
    check_counts(out.runs, out.warmup)?;
    Ok(out)
}

/// What runs, in order.
fn plan(embedding: Embedding) -> Vec<(usize, Setup)> {
    common::plan(match embedding {
        Embedding::Device => BUDGETS_MIB,
        Embedding::HostRows => HOST_ROWS_BUDGETS_MIB,
    })
}

/// Where the three options end: at the three tokens before the last.
fn options(tokens: usize) -> [usize; 3] {
    [tokens - 4, tokens - 3, tokens - 2]
}

/// What the bit check compares: the logits, then the probabilities.
fn values(answer: &Answer) -> Vec<f64> {
    answer
        .logits
        .iter()
        .chain(&answer.probabilities)
        .copied()
        .collect()
}

/// What the output says about what was timed and what was left out.
fn notes(args: &Args) -> String {
    let host_rows = args.embedding == Embedding::HostRows;
    let timed = format!(
        "one `arcmodel::question{}` call per request: {}, layers 0 to 23, the final \
         norm and the pointer head (about {} MiB of weights), on {} token ids (the tests' 23, \
         repeated) as a choice question with 3 options. The upload of the ids and the option \
         offsets, the read-back of the pointer's results, and the dot products and softmax on \
         the host are inside the time.",
        if host_rows { "_with" } else { "" },
        if host_rows {
            "the embedding rows read from the table's copy in host memory and uploaded (inside \
             the time; the 485 MiB table is never in the budget)"
        } else {
            "the embedding"
        },
        if host_rows { 952 } else { 1437 },
        args.tokens
    );
    common::notes(
        &timed,
        "comparing the answers (3 logits, then 3 probabilities, bit for bit)",
        if host_rows {
            "`arcmodel::question_with` declares its own order of accesses, without the table, \
             and clears it on entry and on exit, so the order is not declared across requests. \
             1024 MiB holds everything, 480 MiB is about half of it and 240 MiB about a quarter."
        } else {
            "`arcmodel::question` declares its own order of accesses and clears it on entry and \
             on exit, so the order is not declared across requests: this program never \
             prefetches the embedding table. 1536 MiB holds everything, 768 MiB is about half of \
             it and 512 MiB about a third; there is no quarter, because the embedding table \
             alone is 485 MiB and moves whole."
        },
        "This is the whole question path, not the whole model: the signal heads, the routing \
         heads and the vision tower do not run. Do not set these numbers beside `trunkbench`'s, \
         which are of the trunk alone.",
        args.warmup,
        args.runs,
    )
}

/// Runs one configuration: a new manager, the weights loaded, and then
/// [`common::measure`] on the question.
fn measure(
    args: &Args,
    dir: &Path,
    budget_mib: usize,
    setup: Setup,
    reference: Option<&[f64]>,
) -> Result<Measured<f64>, Box<dyn Error>> {
    let mut mgr = manager(budget_mib, setup);
    let arc = arc::load(&mut mgr, dir)?;
    let (ids, options) = (ids(args.tokens), options(args.tokens));
    let q = Question {
        ids: &ids,
        options: &options,
        kind: QuestionKind::Choice,
    };
    common::measure(
        &mut mgr,
        (budget_mib, setup),
        args.warmup,
        args.runs,
        reference,
        |mgr| Ok(question_with(mgr, &arc, &q, args.embedding)?),
        |answer| Ok(values(answer)),
    )
}

/// Returns whether every timed question had the bits of the run that fits.
fn run(args: &Args) -> Result<bool, Box<dyn Error>> {
    let dir = arc_dir()?;
    println!("{}", scope(args.embedding));
    println!("{}", notes(args));
    let mut results: Vec<Measured<f64>> = Vec::new();
    for (budget_mib, setup) in plan(args.embedding) {
        eprintln!("[question] {budget_mib} MiB, {}", setup.label);
        let reference = results.first().map(|fits| fits.first_output.as_slice());
        results.push(measure(args, &dir, budget_mib, setup, reference)?);
    }

    let flags = format!(
        "--tokens {} --runs {} --warmup {}",
        args.tokens, args.runs, args.warmup
    );
    let (report, all_equal) = common::report(&flags, args.runs, &results);
    print!("{report}");
    Ok(all_equal)
}

fn main() -> ExitCode {
    exit_code(parse_args(std::env::args().skip(1)), USAGE, run)
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;
    use arcmodel::ModelError;
    use common::{FITS, MIB};
    use weights::arc::{ArcWeights, EMBEDDING};

    fn args(list: &[&str]) -> Result<Args, String> {
        parse_args(list.iter().map(|s| s.to_string()))
    }

    #[test]
    fn the_defaults_are_64_tokens_with_20_runs_and_3_warmups() {
        assert_eq!(
            args(&[]),
            Ok(Args {
                embedding: Embedding::Device,
                tokens: 64,
                runs: 20,
                warmup: 3
            })
        );
    }

    #[test]
    fn every_flag_is_read() {
        assert_eq!(
            args(&["--tokens", "300", "--runs", "5", "--warmup", "1"]),
            Ok(Args {
                embedding: Embedding::Device,
                tokens: 300,
                runs: 5,
                warmup: 1
            })
        );
    }

    #[test]
    fn fewer_than_4_tokens_or_more_than_512_are_refused() {
        assert!(args(&["--tokens", "3"]).unwrap_err().contains("at least 4"));
        assert!(
            args(&["--tokens", "513"])
                .unwrap_err()
                .contains("at most 512")
        );
        assert!(args(&["--tokens", "4"]).is_ok());
        assert!(args(&["--tokens", "512"]).is_ok());
    }

    #[test]
    fn fewer_than_five_runs_or_no_warmup_are_refused() {
        assert!(args(&["--runs", "4"]).unwrap_err().contains("at least 5"));
        assert!(args(&["--warmup", "0"]).unwrap_err().contains("at least 1"));
    }

    #[test]
    fn a_bad_number_a_missing_value_and_an_unknown_flag_are_refused() {
        assert!(args(&["--runs", "many"]).unwrap_err().contains("a number"));
        assert!(args(&["--runs"]).unwrap_err().contains("needs a value"));
        // There is one series only, so `trunkbench`'s flag for it is unknown.
        assert!(
            args(&["--series", "trunk"])
                .unwrap_err()
                .contains("--series")
        );
    }

    #[test]
    fn the_embedding_option_is_read_and_changes_the_first_line_budgets_and_notes() {
        let host = args(&["--embedding", "host-rows"]).unwrap();
        assert_eq!(host.embedding, Embedding::HostRows);
        assert!(
            args(&["--embedding", "gpu"])
                .unwrap_err()
                .contains("device or host-rows")
        );
        assert_eq!(
            scope(Embedding::HostRows),
            "SCOPE: whole question path (embedding rows read on the host, layers 0-23, norm, pointer)"
        );
        let budgets: Vec<usize> = plan(Embedding::HostRows).iter().map(|p| p.0).collect();
        assert_eq!(budgets, [1024, 480, 480, 480, 480, 240, 240, 240, 240]);
        let n = notes(&host);
        assert!(n.contains("host memory"), "{n}");
        assert!(n.contains("never in the budget"), "{n}");
        assert!(n.contains("not the whole model"), "{n}");
        assert!(!n.contains("1437 MiB"), "{n}");
    }

    #[test]
    fn the_first_line_says_the_whole_question_path() {
        assert_eq!(
            SCOPE,
            "SCOPE: whole question path (embedding, layers 0-23, norm, pointer)"
        );
    }

    #[test]
    fn the_budget_that_fits_runs_first_then_four_configurations_at_768_and_at_512() {
        let plan = plan(Embedding::Device);
        let budgets: Vec<usize> = plan.iter().map(|p| p.0).collect();
        assert_eq!(budgets, [1536, 768, 768, 768, 768, 512, 512, 512, 512]);
        assert_eq!(plan[0], (1536, FITS));
        let labels: Vec<&str> = plan.iter().skip(1).take(4).map(|p| p.1.label).collect();
        assert_eq!(
            labels,
            [
                "LRU",
                "lookahead",
                "lookahead, prefetch 14",
                "lookahead, prefetch 28"
            ]
        );
    }

    #[test]
    fn the_options_end_at_the_three_tokens_before_the_query() {
        assert_eq!(options(4), [0, 1, 2]);
        assert_eq!(options(64), [60, 61, 62]);
    }

    /// Without weights a question that passes its checks fails at the first
    /// weight it looks for, before anything is launched.
    #[test]
    fn the_input_passes_the_checks_of_a_question_at_every_allowed_length() {
        let arc = ArcWeights {
            model: vec![],
            upper: vec![],
            pointer: vec![],
        };
        for tokens in [MIN_TOKENS, 64, 65, MAX_TOKENS] {
            let mut mgr = manager(1, FITS);
            let (ids, options) = (ids(tokens), options(tokens));
            let q = Question {
                ids: &ids,
                options: &options,
                kind: QuestionKind::Choice,
            };
            match question_with(&mut mgr, &arc, &q, Embedding::Device) {
                Err(ModelError::Missing(name)) => assert_eq!(name, EMBEDDING),
                other => panic!("{tokens} tokens: {other:?}"),
            }
        }
    }

    #[test]
    fn the_bit_check_sees_every_logit_and_every_probability() {
        let answer = Answer {
            logits: vec![1.0, 2.0],
            probabilities: vec![0.25, 0.75],
        };
        assert_eq!(values(&answer), [1.0, 2.0, 0.25, 0.75]);
    }

    #[test]
    fn the_notes_say_what_is_timed_what_is_not_and_why_there_is_no_quarter() {
        let notes = notes(&args(&["--tokens", "77"]).unwrap());
        for part in [
            "layers 0 to 23",
            "77 token ids",
            "are inside the time",
            "Not timed",
            "comparing the answers",
            "never prefetches the embedding table",
            "no quarter",
            "485 MiB",
            "not the whole model",
            "the trunk alone",
        ] {
            assert!(notes.contains(part), "no {part:?} in:\n{notes}");
        }
    }

    /// The whole plan with very few requests. Nothing here prints a time.
    #[test]
    #[ignore = "needs a GPU and ARC's files (set ARC_DIR)"]
    fn every_configuration_keeps_the_bits_and_stays_within_its_budget() {
        let dir: PathBuf = arc_dir().expect("ARC_DIR");
        let args = Args {
            embedding: Embedding::Device,
            tokens: 64,
            runs: 2,
            warmup: 1,
        };
        let mut reference: Option<Vec<f64>> = None;
        for (budget_mib, setup) in plan(args.embedding) {
            let case = format!("{budget_mib} MiB, {}", setup.label);
            let m = measure(&args, &dir, budget_mib, setup, reference.as_deref())
                .unwrap_or_else(|e| panic!("{case}: {e}"));
            assert_eq!(m.differences, [], "{case}");
            assert!(m.peak_resident_bytes <= budget_mib * MIB, "{case}");
            assert_eq!(m.counters.to_host_mib, 0.0, "{case}");
            if reference.is_none() {
                assert_eq!(m.first_output.len(), 6, "{case}");
                assert!(m.first_output.iter().all(|v| v.is_finite()), "{case}");
                assert_eq!(m.counters.reloads, 0.0, "{case}: nothing reloads");
                reference = Some(m.first_output);
            } else {
                assert!(m.counters.reloads > 0.0, "{case}: it does not fit");
            }
        }
        assert!(reference.is_some(), "the plan is empty");
    }
}
