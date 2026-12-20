//! Step d of milestone 2, for ARC's trunk alone: how long a request takes when
//! the weights do not fit in the budget.
//!
//!   ARC_DIR=$HOME/models/arc-1.0-20261111 \
//!   cargo run --release -p arcmodel --example trunkbench -- \
//!       [--series trunk|layers] [--tokens N] [--runs N] [--warmup N]
//!
//! **Scope: the trunk only.** None of these numbers is a whole-model number.
//! The first line printed says which series ran.
//!
//! - `trunk`: `arcmodel::trunk` as a caller runs it (the embedding, layers 0 to
//!   11 and the final norm: 960 MiB of weights), with budgets of 1024 MiB
//!   (everything fits), 768 and 512 MiB (about half). The embedding table is
//!   485 MiB and moves whole, so no budget below that can run it.
//! - `layers`: layers 0 to 11 on a fixed hidden state, with no embedding and no
//!   norm (475 MiB of weights), with budgets of 512 MiB (fits), 240 (about
//!   half) and 120 (about a quarter). This is the series with a true half and
//!   quarter.
//!
//! For each budget that does not fit, four configurations run: LRU; lookahead;
//! lookahead with `prefetch_depth` 14; and with 28. The depth counts tensors,
//! and a linear attention layer has 14 (a full attention one 11), so these
//! reach about one and two layers ahead.
//!
//! Each configuration is a new `Manager` that loads the weights, runs `--warmup`
//! requests untimed, then `--runs` timed ones in the same manager: the steady
//! state of a server. The output of every timed request is compared bit for bit
//! with the run that fits, outside the timer; any difference is printed and the
//! exit status is 1. It is also 1, with no table, if the manager's trace drops
//! an event: the stall is summed from it.
//!
//! Needs a GPU, the three weight files of release `20261111` in `ARC_DIR`, and
//! about 2 GiB of page-locked host memory.

mod common;

use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arcmodel::{HIDDEN, LAYERS, ModelError, embed, layer, trunk};
use common::{Counters, MIB, Summary, count, hidden, hidden_text, stall, table};
use cutile::api;
use cutile::half::bf16;
use cutile::prelude::{DeviceOp, Reshape, Tensor, ToHostVecOp};
use tiermem::{Config, Manager, Policy, TensorId};
use weights::arc::{self, ArcWeights};

/// The 23 token ids of `arcmodel/tests/common/mod.rs`, repeated up to the
/// length asked for.
const IDS: [i32; 23] = [
    760, 6511, 314, 9338, 369, 11, 248044, 1024, 77, 130000, 42, 9, 200001, 5, 3333, 18, 99999, 2,
    248319, 0, 4096, 65535, 12345,
];

const USAGE: &str =
    "usage: trunkbench [--series trunk|layers] [--tokens N] [--runs N] [--warmup N]";

#[derive(Debug, Clone, Copy, PartialEq)]
enum Series {
    Trunk,
    Layers,
}

impl Series {
    fn name(self) -> &'static str {
        match self {
            Series::Trunk => "trunk",
            Series::Layers => "layers",
        }
    }

    /// The first line of the output: what the numbers are numbers of.
    fn scope(self) -> &'static str {
        match self {
            Series::Trunk => "SCOPE: trunk only (embedding, layers 0-11, norm)",
            Series::Layers => "SCOPE: layers 0-11 only (no embedding, no norm)",
        }
    }

    /// The budgets in MiB; the first holds the whole working set.
    fn budgets_mib(self) -> [usize; 3] {
        match self {
            Series::Trunk => [1024, 768, 512],
            Series::Layers => [512, 240, 120],
        }
    }
}

#[derive(Debug, PartialEq)]
struct Args {
    series: Series,
    tokens: usize,
    runs: usize,
    warmup: usize,
}

fn value(it: &mut impl Iterator<Item = String>, name: &str) -> Result<String, String> {
    it.next().ok_or_else(|| format!("{name} needs a value"))
}

fn number(it: &mut impl Iterator<Item = String>, name: &str) -> Result<usize, String> {
    let v = value(it, name)?;
    v.parse()
        .map_err(|_| format!("{name} needs a number, not {v:?}"))
}

fn parse_args(args: impl IntoIterator<Item = String>) -> Result<Args, String> {
    let mut out = Args {
        series: Series::Trunk,
        tokens: 64,
        runs: 20,
        warmup: 3,
    };
    let mut it = args.into_iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--series" => {
                out.series = match value(&mut it, "--series")?.as_str() {
                    "trunk" => Series::Trunk,
                    "layers" => Series::Layers,
                    other => return Err(format!("--series needs trunk or layers, not {other:?}")),
                }
            }
            "--tokens" => out.tokens = number(&mut it, "--tokens")?,
            "--runs" => out.runs = number(&mut it, "--runs")?,
            "--warmup" => out.warmup = number(&mut it, "--warmup")?,
            other => return Err(format!("unknown argument {other:?}")),
        }
    }
    if out.tokens < 1 {
        return Err("--tokens needs at least 1".to_string());
    }
    if out.runs < 5 {
        return Err("--runs needs at least 5".to_string());
    }
    if out.warmup < 1 {
        return Err("--warmup needs at least 1".to_string());
    }
    Ok(out)
}

/// One way to run a request: the policy, and how many tensors ahead to prefetch.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Setup {
    label: &'static str,
    policy: Policy,
    prefetch_depth: usize,
}

const FITS: Setup = Setup {
    label: "fits",
    policy: Policy::EvictLookahead,
    prefetch_depth: 0,
};
const LRU: Setup = Setup {
    label: "LRU",
    policy: Policy::EvictLru,
    prefetch_depth: 0,
};
const LOOKAHEAD: Setup = Setup {
    label: "lookahead",
    policy: Policy::EvictLookahead,
    prefetch_depth: 0,
};
const PREFETCH_14: Setup = Setup {
    label: "lookahead, prefetch 14",
    policy: Policy::EvictLookahead,
    prefetch_depth: 14,
};
const PREFETCH_28: Setup = Setup {
    label: "lookahead, prefetch 28",
    policy: Policy::EvictLookahead,
    prefetch_depth: 28,
};
/// The configurations of a budget that does not fit.
const SQUEEZED: [Setup; 4] = [LRU, LOOKAHEAD, PREFETCH_14, PREFETCH_28];

/// What runs, in order: the budget that fits first (its output is the
/// reference for the others), then each smaller one with every configuration.
fn plan(series: Series) -> Vec<(usize, Setup)> {
    let [fits, smaller @ ..] = series.budgets_mib();
    let mut plan = vec![(fits, FITS)];
    for budget_mib in smaller {
        plan.extend(SQUEEZED.map(|setup| (budget_mib, setup)));
    }
    plan
}

fn ids(tokens: usize) -> Vec<i32> {
    IDS.iter().copied().cycle().take(tokens).collect()
}

/// Where `got` and `want` first differ in their bits, with both values. A NaN
/// equals the same NaN, and 0.0 differs from -0.0. The two have the same length.
fn first_difference(got: &[f32], want: &[f32]) -> Option<(usize, f32, f32)> {
    got.iter()
        .zip(want)
        .position(|(g, w)| g.to_bits() != w.to_bits())
        .map(|i| (i, got[i], want[i]))
}

/// A timed request whose output was not the reference's.
#[derive(Debug, PartialEq)]
struct Difference {
    request: usize,
    index: usize,
    got: f32,
    want: f32,
}

/// One configuration's results.
struct Measured {
    budget_mib: usize,
    setup: Setup,
    /// One time per timed request.
    times: Vec<Duration>,
    /// Per timed request.
    counters: Counters,
    /// Per timed request: the sum of the durations of the `Reload` events.
    stall: Duration,
    /// Over the whole run, warmup included.
    peak_resident_bytes: usize,
    /// All the warmup requests together. Only the real-file test reads it: the
    /// first request after loading reloads every tensor it uses.
    #[cfg_attr(not(test), allow(dead_code))]
    warmup_reloads: u64,
    /// The output of the first timed request.
    first_output: Vec<f32>,
    differences: Vec<Difference>,
}

const HEADER: [&str; 10] = [
    "Budget (MiB)",
    "Configuration",
    "Per request, ms: median (min to max)",
    "Reloads",
    "To device (MiB)",
    "To host (MiB)",
    "Prefetches (cancelled)",
    "Stall (ms)",
    "Hidden",
    "Peak resident (MiB)",
];

/// The table's rows, in the order of `results`. "Hidden" is for the
/// configurations that prefetch: against the lookahead run of the same budget
/// and the run that fits.
fn rows(results: &[Measured]) -> Vec<Vec<String>> {
    let median = |m: &Measured| Summary::of(&m.times).median;
    results
        .iter()
        .map(|m| {
            let c = &m.counters;
            let hidden_cell = if m.setup.prefetch_depth == 0 {
                "—".to_string()
            } else {
                let lookahead = results
                    .iter()
                    .find(|r| r.setup == LOOKAHEAD && r.budget_mib == m.budget_mib);
                let fits = results.iter().find(|r| r.setup == FITS);
                match (lookahead, fits) {
                    (Some(l), Some(f)) => hidden_text(hidden(median(l), median(m), median(f))),
                    _ => "—".to_string(),
                }
            };
            vec![
                m.budget_mib.to_string(),
                m.setup.label.to_string(),
                Summary::of(&m.times).to_string(),
                count(c.reloads),
                format!("{:.1}", c.to_device_mib),
                format!("{:.1}", c.to_host_mib),
                format!(
                    "{} ({})",
                    count(c.prefetches),
                    count(c.prefetches_cancelled)
                ),
                format!("{:.1}", m.stall.as_secs_f64() * 1000.0),
                hidden_cell,
                (m.peak_resident_bytes / MIB).to_string(),
            ]
        })
        .collect()
}

/// What the output says about what was timed and what was left out.
fn notes(args: &Args) -> String {
    let (timed, order, scope) = match args.series {
        Series::Trunk => (
            "one `arcmodel::trunk` call per request: the embedding, layers 0 to 11 and the \
             final norm (960 MiB of weights). The upload of the token ids is inside the time.",
            "`arcmodel::trunk` declares its own order of accesses and clears it on entry and \
             on exit, so the order is not declared across requests: this series never \
             prefetches the embedding table.",
            "This is the trunk alone, not a whole-model number.",
        ),
        Series::Layers => (
            "one `arcmodel::layer` call for each of layers 0 to 11 (475 MiB of weights), on a \
             hidden state made once and uploaded before the timer starts. The embedding table \
             (unregistered, so out of the budget) and the final norm are not run.",
            "The order of the layers is declared two requests ahead at the start and one more \
             request after each request, so lookahead and prefetch see across requests.",
            "This is layers 0 to 11 alone, less than the trunk and not a whole-model number.",
        ),
    };
    format!(
        "- Timed: {timed} Every kernel is waited for, so the timer stops when the call returns.\n\
         - Not timed: loading and page-locking the weights, compiling the kernels, the {w} warmup \
         requests, and reading the output back.\n\
         - Each configuration is a new manager: {w} warmup requests, then {r} timed ones in the \
         same manager.\n\
         - {order}\n\
         - Reloads, MiB moved and prefetches are per timed request. Stall is the sum of the \
         durations of the `Reload` events per request: for a prefetched tensor, only what was \
         left of the wait. Peak resident is over the whole run.\n\
         - Hidden = (lookahead - prefetch) / (lookahead - fits) from the medians, the measure of \
         \"Overhead hidden\" in the README; \"none\" below 10%.\n\
         - {scope}",
        w = args.warmup,
        r = args.runs
    )
}

/// What a request starts from.
enum Input {
    Ids(Vec<i32>),
    /// The hidden state after the embedding, to start the layers from.
    Hidden {
        tokens: usize,
        values: Vec<f32>,
    },
}

fn read_back(t: &Tensor<f32>) -> Result<Vec<f32>, Box<dyn Error>> {
    Ok(t.dup().to_host_vec().sync()?)
}

fn upload(values: Vec<f32>, tokens: usize) -> Result<Tensor<f32>, Box<dyn Error>> {
    Ok(api::copy_host_vec_to_device(&Arc::new(values))
        .sync()?
        .reshape(&[tokens, HIDDEN])?)
}

fn input(args: &Args, dir: &Path) -> Result<Input, Box<dyn Error>> {
    let ids = ids(args.tokens);
    match args.series {
        Series::Trunk => Ok(Input::Ids(ids)),
        Series::Layers => {
            // `embed` needs the 485 MiB table in the budget, which the smaller
            // budgets of this series do not have: make the hidden state once,
            // here, and upload it again for each configuration.
            let mut mgr = Manager::new(Config::new(1024 * MIB, Policy::EvictLookahead));
            let arc = arc::load(&mut mgr, dir)?;
            let values = read_back(&embed(&mut mgr, &arc, &ids)?)?;
            Ok(Input::Hidden {
                tokens: ids.len(),
                values,
            })
        }
    }
}

/// What one request does.
enum Workload {
    Trunk(Vec<i32>),
    Layers {
        x0: Tensor<f32>,
        /// One request's weights in the order it uses them.
        order: Vec<TensorId>,
    },
}

impl Workload {
    fn new(mgr: &mut Manager, arc: &ArcWeights, input: &Input) -> Result<Self, Box<dyn Error>> {
        Ok(match input {
            Input::Ids(ids) => Workload::Trunk(ids.clone()),
            Input::Hidden { tokens, values } => {
                // This series does not run the table, so it stays out of the budget.
                let table = arc
                    .embedding()
                    .ok_or("the weights have no embedding table")?;
                mgr.unregister::<bf16>(table)?;
                let order: Vec<TensorId> = (0..LAYERS).flat_map(|i| arc.layer(i)).collect();
                // Two requests ahead to start with, one more after each request,
                // so that lookahead and prefetch see across requests.
                // `arcmodel::trunk` cannot do this: it clears the plan on entry
                // and on exit.
                mgr.clear_expected();
                mgr.expect_accesses(&order)?;
                mgr.expect_accesses(&order)?;
                Workload::Layers {
                    x0: upload(values.clone(), *tokens)?,
                    order,
                }
            }
        })
    }

    /// One request. Every kernel is waited for, so the call returns when the
    /// output is ready.
    fn request(&mut self, mgr: &mut Manager, arc: &ArcWeights) -> Result<Tensor<f32>, ModelError> {
        match self {
            Workload::Trunk(ids) => trunk(mgr, arc, ids),
            Workload::Layers { x0, order } => {
                let mut x = layer(mgr, arc, 0, x0)?;
                for i in 1..LAYERS {
                    x = layer(mgr, arc, i, &x)?;
                }
                mgr.expect_accesses(order)?;
                Ok(x)
            }
        }
    }
}

/// The stall of the events from position `events_before` of `mgr`'s trace on.
/// A full trace stores no later event, so the sum would be too low: that is an
/// error, not a number. It stays full once it is, so events dropped during the
/// warmup mean that those of the timed requests were dropped too.
fn timed_stall(mgr: &Manager, events_before: usize) -> Result<Duration, String> {
    let dropped = mgr.trace().dropped();
    if dropped > 0 {
        return Err(format!(
            "the manager's trace dropped {dropped} events, so the stall cannot be summed: \
             use fewer --runs or --warmup, or raise Config::trace_capacity"
        ));
    }
    Ok(stall(&mgr.trace().events()[events_before..]))
}

/// Runs one configuration: a new manager, the weights loaded, `args.warmup`
/// untimed requests and `args.runs` timed ones. `reference` is the output the
/// run that fits gave; without it (that run itself) the first timed output is
/// the reference for the rest.
fn measure(
    args: &Args,
    dir: &Path,
    input: &Input,
    budget_mib: usize,
    setup: Setup,
    reference: Option<&[f32]>,
) -> Result<Measured, Box<dyn Error>> {
    let mut mgr = Manager::new(Config {
        prefetch_depth: setup.prefetch_depth,
        ..Config::new(budget_mib * MIB, setup.policy)
    });
    let arc = arc::load(&mut mgr, dir)?;
    let mut workload = Workload::new(&mut mgr, &arc, input)?;
    let loaded = mgr.stats();
    for _ in 0..args.warmup {
        workload.request(&mut mgr, &arc)?;
    }
    let before = mgr.stats();
    let events_before = mgr.trace().events().len();

    let mut times = Vec::with_capacity(args.runs);
    let mut first_output: Option<Vec<f32>> = None;
    let mut differences = Vec::new();
    for request in 0..args.runs {
        let start = Instant::now();
        let out = workload.request(&mut mgr, &arc)?;
        times.push(start.elapsed());
        // From here on nothing is timed.
        let values = read_back(&out)?;
        if first_output.is_none() {
            first_output = Some(values.clone());
        }
        let want = reference
            .or(first_output.as_deref())
            .expect("the first output was just set");
        if want.len() != values.len() {
            return Err(format!(
                "the output has {} values, the reference {}",
                values.len(),
                want.len()
            )
            .into());
        }
        if let Some((index, got, want)) = first_difference(&values, want) {
            differences.push(Difference {
                request,
                index,
                got,
                want,
            });
        }
    }
    let after = mgr.stats();
    let stall_total = timed_stall(&mgr, events_before)?;
    Ok(Measured {
        budget_mib,
        setup,
        times,
        counters: Counters::per_request(&before, &after, args.runs),
        stall: stall_total / args.runs as u32,
        peak_resident_bytes: after.peak_resident_bytes,
        warmup_reloads: before.reloads - loaded.reloads,
        first_output: first_output.expect("at least one timed request"),
        differences,
    })
}

fn arc_dir() -> Result<PathBuf, String> {
    std::env::var("ARC_DIR")
        .map(PathBuf::from)
        .map_err(|_| "set ARC_DIR to the directory holding ARC 1.0's files".to_string())
}

/// Returns whether every timed request had the bits of the run that fits.
fn run(args: &Args) -> Result<bool, Box<dyn Error>> {
    let dir = arc_dir()?;
    println!("{}", args.series.scope());
    println!("{}", notes(args));
    let input = input(args, &dir)?;
    let mut results: Vec<Measured> = Vec::new();
    for (budget_mib, setup) in plan(args.series) {
        eprintln!("[{}] {budget_mib} MiB, {}", args.series.name(), setup.label);
        let reference = results.first().map(|fits| fits.first_output.as_slice());
        results.push(measure(args, &dir, &input, budget_mib, setup, reference)?);
    }

    let mut all_equal = true;
    for m in &results {
        for d in &m.differences {
            all_equal = false;
            println!(
                "WRONG: {} MiB, {}: timed request {} differs from the run that fits at element {}: {:e} against {:e}",
                m.budget_mib, m.setup.label, d.request, d.index, d.got, d.want
            );
        }
    }
    println!(
        "\nGPU: (fill in)   Date: (fill in)   Commit: (fill in)   Flags: --series {} --tokens {} --runs {} --warmup {}\n",
        args.series.name(),
        args.tokens,
        args.runs,
        args.warmup
    );
    print!("{}", table(&HEADER, &rows(&results)));
    if all_equal {
        println!(
            "\nEvery timed request had the bits of the run that fits ({} requests per configuration).",
            args.runs
        );
    }
    Ok(all_equal)
}

fn main() -> ExitCode {
    let args = match parse_args(std::env::args().skip(1)) {
        Ok(args) => args,
        Err(why) => {
            eprintln!("{why}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&args) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiermem::Hint;

    fn args(list: &[&str]) -> Result<Args, String> {
        parse_args(list.iter().map(|s| s.to_string()))
    }

    #[test]
    fn the_defaults_are_the_trunk_at_64_tokens_with_20_runs_and_3_warmups() {
        assert_eq!(
            args(&[]),
            Ok(Args {
                series: Series::Trunk,
                tokens: 64,
                runs: 20,
                warmup: 3
            })
        );
    }

    #[test]
    fn every_flag_is_read() {
        assert_eq!(
            args(&[
                "--series", "layers", "--tokens", "23", "--runs", "5", "--warmup", "1"
            ]),
            Ok(Args {
                series: Series::Layers,
                tokens: 23,
                runs: 5,
                warmup: 1
            })
        );
    }

    #[test]
    fn fewer_than_five_runs_or_no_warmup_or_no_tokens_are_refused() {
        assert!(args(&["--runs", "4"]).unwrap_err().contains("at least 5"));
        assert!(args(&["--warmup", "0"]).unwrap_err().contains("at least 1"));
        assert!(args(&["--tokens", "0"]).unwrap_err().contains("at least 1"));
        assert!(args(&["--runs", "5", "--warmup", "1"]).is_ok());
    }

    #[test]
    fn a_bad_series_a_bad_number_a_missing_value_and_an_unknown_flag_are_refused() {
        assert!(
            args(&["--series", "both"])
                .unwrap_err()
                .contains("trunk or layers")
        );
        assert!(args(&["--runs", "many"]).unwrap_err().contains("a number"));
        assert!(args(&["--runs"]).unwrap_err().contains("needs a value"));
        assert!(args(&["--depth", "3"]).unwrap_err().contains("--depth"));
    }

    #[test]
    fn the_first_line_says_what_the_series_is() {
        assert_eq!(
            Series::Trunk.scope(),
            "SCOPE: trunk only (embedding, layers 0-11, norm)"
        );
        assert_eq!(
            Series::Layers.scope(),
            "SCOPE: layers 0-11 only (no embedding, no norm)"
        );
    }

    #[test]
    fn a_series_runs_the_budget_that_fits_first_then_four_configurations_of_each_smaller_one() {
        let plan = plan(Series::Trunk);
        assert_eq!(plan.len(), 9);
        assert_eq!(plan[0], (1024, FITS));
        let budgets: Vec<usize> = plan.iter().map(|p| p.0).collect();
        assert_eq!(budgets, [1024, 768, 768, 768, 768, 512, 512, 512, 512]);
        let labels: Vec<&str> = plan[1..5].iter().map(|p| p.1.label).collect();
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

    /// The distinct budgets of a series, in order.
    fn plan_budgets(series: Series) -> Vec<usize> {
        let mut budgets: Vec<usize> = plan(series).iter().map(|p| p.0).collect();
        budgets.dedup();
        budgets
    }

    #[test]
    fn the_series_budgets_are_the_ones_in_the_plan_of_the_milestone() {
        assert_eq!(plan_budgets(Series::Trunk), [1024, 768, 512]);
        assert_eq!(plan_budgets(Series::Layers), [512, 240, 120]);
        assert_eq!(plan(Series::Layers).len(), 9);
    }

    #[test]
    fn the_prefetch_depths_are_a_layer_and_two_layers_of_tensors() {
        // 14 tensors in a linear attention layer, 28 for two.
        assert_eq!(PREFETCH_14.prefetch_depth, 14);
        assert_eq!(PREFETCH_28.prefetch_depth, 28);
        assert_eq!(
            FITS.prefetch_depth + LRU.prefetch_depth + LOOKAHEAD.prefetch_depth,
            0
        );
    }

    #[test]
    fn the_ids_are_the_23_of_the_tests_repeated() {
        assert_eq!(ids(23), IDS);
        let long = ids(50);
        assert_eq!(long.len(), 50);
        assert_eq!(&long[23..46], &IDS);
        assert_eq!(&long[46..], &IDS[..4]);
        assert_eq!(ids(1), [760]);
    }

    #[test]
    fn equal_outputs_have_no_difference() {
        assert_eq!(
            first_difference(&[1.0, 2.0, f32::NAN], &[1.0, 2.0, f32::NAN]),
            None
        );
    }

    #[test]
    fn the_first_differing_bit_is_found_with_both_values() {
        let want = [1.0f32, 2.0, 3.0, 4.0];
        let mut got = want;
        got[2] = f32::from_bits(3.0f32.to_bits() + 1);
        got[3] = 5.0;
        assert_eq!(first_difference(&got, &want), Some((2, got[2], 3.0)));
    }

    #[test]
    fn zero_and_minus_zero_differ_as_bits() {
        assert_eq!(first_difference(&[0.0], &[-0.0]), Some((0, 0.0, -0.0)));
    }

    fn measured(budget_mib: usize, setup: Setup, ms: u64) -> Measured {
        Measured {
            budget_mib,
            setup,
            times: vec![Duration::from_millis(ms); 5],
            counters: Counters {
                reloads: 65.0,
                to_device_mib: 678.4,
                to_host_mib: 0.0,
                prefetches: 20.0,
                prefetches_cancelled: 0.04,
            },
            stall: Duration::from_micros(12_340),
            peak_resident_bytes: 803_932_736,
            warmup_reloads: 161,
            first_output: vec![],
            differences: vec![],
        }
    }

    #[test]
    fn a_table_row_has_a_cell_for_each_column() {
        let rows = rows(&[measured(1024, FITS, 1000), measured(768, LOOKAHEAD, 1900)]);
        assert!(rows.iter().all(|r| r.len() == HEADER.len()));
        assert_eq!(
            rows[1],
            [
                "768",
                "lookahead",
                "1900.0 (1900.0 to 1900.0)",
                "65",
                "678.4",
                "0.0",
                "20 (0.04)",
                "12.3",
                "—",
                "766"
            ]
        );
    }

    #[test]
    fn hidden_compares_a_prefetch_run_with_the_lookahead_run_of_its_budget_and_the_run_that_fits() {
        let results = [
            measured(1024, FITS, 1000),
            measured(768, LOOKAHEAD, 1900),
            measured(768, PREFETCH_14, 1400),
            measured(512, LOOKAHEAD, 3000),
            measured(512, PREFETCH_14, 2900),
        ];
        let rows = rows(&results);
        // (1.9 - 1.4) / (1.9 - 1.0) = 55.6%, and (3.0 - 2.9) / (3.0 - 1.0) = 5%.
        assert_eq!(rows[2][8], "56%");
        assert_eq!(rows[4][8], "none");
        assert_eq!(rows[0][8], "—");
        assert_eq!(rows[1][8], "—");
    }

    #[test]
    fn hidden_says_so_when_the_lookahead_run_was_not_slower_than_the_one_that_fits() {
        let results = [
            measured(1024, FITS, 1000),
            measured(768, LOOKAHEAD, 1000),
            measured(768, PREFETCH_14, 900),
        ];
        assert_eq!(rows(&results)[2][8], "nothing to hide");
    }

    #[test]
    fn the_notes_say_what_is_not_timed_and_what_each_series_cannot_prefetch() {
        let trunk = notes(&args(&[]).unwrap());
        assert!(trunk.contains("Not timed"), "{trunk}");
        assert!(
            trunk.contains("never prefetches the embedding table"),
            "{trunk}"
        );
        assert!(trunk.contains("not a whole-model number"), "{trunk}");
        let layers = notes(&args(&["--series", "layers"]).unwrap());
        assert!(layers.contains("two requests ahead"), "{layers}");
        assert!(layers.contains("not a whole-model number"), "{layers}");
        assert!(!layers.contains("never prefetches"), "{layers}");
    }

    fn real_dir() -> PathBuf {
        arc_dir().expect("ARC_DIR")
    }

    fn one_timed_request(series: Series) -> Args {
        Args {
            series,
            tokens: 23,
            runs: 1,
            warmup: 1,
        }
    }

    #[test]
    fn a_stall_read_from_a_trace_that_dropped_events_is_an_error() {
        // Room for one event: the registration from host memory.
        let mut mgr = Manager::new(Config {
            trace_capacity: 1,
            ..Config::new(MIB, Policy::EvictLru)
        });
        let a = mgr.register_host(&[1.0f32], &[1], Hint::Evictable).unwrap();
        assert_eq!(timed_stall(&mgr, 0), Ok(Duration::ZERO));

        mgr.ensure_resident(&[a]).unwrap(); // the reload is not stored
        let why = timed_stall(&mgr, 1).unwrap_err();
        assert!(why.contains("dropped"), "{why}");
    }

    /// Nothing here prints a time.
    #[test]
    #[ignore = "needs a GPU and ARC's files (set ARC_DIR)"]
    fn the_trunk_series_keeps_the_bits_and_reloads_as_it_did_when_measured_by_hand() {
        let (dir, args) = (real_dir(), one_timed_request(Series::Trunk));
        let input = input(&args, &dir).unwrap();
        let fits = measure(&args, &dir, &input, 1024, FITS, None).unwrap();
        assert_eq!(fits.differences, []);
        assert_eq!(fits.counters.reloads, 0.0, "nothing reloads when it fits");

        let tight = measure(
            &args,
            &dir,
            &input,
            768,
            LOOKAHEAD,
            Some(&fits.first_output),
        )
        .unwrap();
        assert_eq!(tight.differences, []);
        // Measured over two requests before this program: the first loads all
        // 161 tensors, the second reloads 65 and moves about 678 MiB, none to
        // the host.
        assert_eq!(tight.warmup_reloads, 161);
        assert_eq!(tight.counters.reloads, 65.0);
        assert_eq!(tight.counters.to_host_mib, 0.0);
        assert!(
            (tight.counters.to_device_mib - 678.4).abs() < 1.0,
            "{} MiB to the device",
            tight.counters.to_device_mib
        );
    }

    #[test]
    #[ignore = "needs a GPU and ARC's files (set ARC_DIR)"]
    fn the_layers_series_keeps_the_bits_when_it_does_not_fit() {
        let (dir, args) = (real_dir(), one_timed_request(Series::Layers));
        let input = input(&args, &dir).unwrap();
        let fits = measure(&args, &dir, &input, 512, FITS, None).unwrap();
        assert_eq!(fits.differences, []);
        assert_eq!(fits.counters.reloads, 0.0, "nothing reloads when it fits");

        let tight = measure(
            &args,
            &dir,
            &input,
            240,
            PREFETCH_14,
            Some(&fits.first_output),
        )
        .unwrap();
        assert_eq!(tight.differences, []);
        assert!(tight.counters.reloads > 0.0, "240 MiB is about half of 475");
        assert_eq!(tight.counters.to_host_mib, 0.0);
    }
}
