//! What the benchmark programs of this crate share: the token ids, the
//! configurations and the order they run in, the timed loop with its warmup and
//! bit check, the median, minimum and maximum of a set of timings, a run's
//! counters per request, the stall and the eviction and prefetch times read
//! from the manager's trace, the "overhead hidden" measure of the README, and
//! everything printed around the table of results.
//!
//! `trunkbench` (the trunk alone) and `questionbench` (the whole question
//! path) use it. It holds no model code: a program passes its request in as a
//! closure.

#![allow(dead_code)]

use std::error::Error;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use tiermem::{Config, Event, EventKind, Manager, Policy, Stats};

pub const MIB: usize = 1 << 20;

/// The 23 token ids of `arcmodel/tests/common/mod.rs`, repeated up to the
/// length asked for.
pub const IDS: [i32; 23] = [
    760, 6511, 314, 9338, 369, 11, 248044, 1024, 77, 130000, 42, 9, 200001, 5, 3333, 18, 99999, 2,
    248319, 0, 4096, 65535, 12345,
];

pub fn ids(tokens: usize) -> Vec<i32> {
    IDS.iter().copied().cycle().take(tokens).collect()
}

/// The value after the flag `name`.
pub fn value(it: &mut impl Iterator<Item = String>, name: &str) -> Result<String, String> {
    it.next().ok_or_else(|| format!("{name} needs a value"))
}

/// The number after the flag `name`.
pub fn number(it: &mut impl Iterator<Item = String>, name: &str) -> Result<usize, String> {
    let v = value(it, name)?;
    v.parse()
        .map_err(|_| format!("{name} needs a number, not {v:?}"))
}

/// The least a run may time and warm up.
pub fn check_counts(runs: usize, warmup: usize) -> Result<(), String> {
    if runs < 5 {
        return Err("--runs needs at least 5".to_string());
    }
    if warmup < 1 {
        return Err("--warmup needs at least 1".to_string());
    }
    Ok(())
}

/// One way to run a request: the policy, and how many tensors ahead to prefetch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Setup {
    pub label: &'static str,
    pub policy: Policy,
    pub prefetch_depth: usize,
}

pub const FITS: Setup = Setup {
    label: "fits",
    policy: Policy::EvictLookahead,
    prefetch_depth: 0,
};
pub const LRU: Setup = Setup {
    label: "LRU",
    policy: Policy::EvictLru,
    prefetch_depth: 0,
};
pub const LOOKAHEAD: Setup = Setup {
    label: "lookahead",
    policy: Policy::EvictLookahead,
    prefetch_depth: 0,
};
pub const PREFETCH_14: Setup = Setup {
    label: "lookahead, prefetch 14",
    policy: Policy::EvictLookahead,
    prefetch_depth: 14,
};
pub const PREFETCH_28: Setup = Setup {
    label: "lookahead, prefetch 28",
    policy: Policy::EvictLookahead,
    prefetch_depth: 28,
};
/// The configurations of a budget that does not fit.
pub const SQUEEZED: [Setup; 4] = [LRU, LOOKAHEAD, PREFETCH_14, PREFETCH_28];

/// What runs, in order: the budget that fits, the first of `budgets_mib` (its
/// output is the reference for the others), then each smaller one with every
/// configuration.
pub fn plan(budgets_mib: [usize; 3]) -> Vec<(usize, Setup)> {
    let [fits, smaller @ ..] = budgets_mib;
    let mut plan = vec![(fits, FITS)];
    for budget_mib in smaller {
        plan.extend(SQUEEZED.map(|setup| (budget_mib, setup)));
    }
    plan
}

/// A new manager for one configuration.
pub fn manager(budget_mib: usize, setup: Setup) -> Manager {
    Manager::new(Config {
        prefetch_depth: setup.prefetch_depth,
        ..Config::new(budget_mib * MIB, setup.policy)
    })
}

/// A number of an output, compared as its bits.
pub trait Bits: Copy + std::fmt::LowerExp {
    fn bits(self) -> u64;
}

impl Bits for f32 {
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl Bits for f64 {
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

/// Where `got` and `want` first differ in their bits, with both values. A NaN
/// equals the same NaN, and 0.0 differs from -0.0. The two have the same length.
pub fn first_difference<T: Bits>(got: &[T], want: &[T]) -> Option<(usize, T, T)> {
    got.iter()
        .zip(want)
        .position(|(g, w)| g.bits() != w.bits())
        .map(|i| (i, got[i], want[i]))
}

/// A timed request whose output was not the reference's.
#[derive(Debug, PartialEq)]
pub struct Difference<T = f32> {
    pub request: usize,
    pub index: usize,
    pub got: T,
    pub want: T,
}

/// One configuration's results, with outputs made of `T`.
pub struct Measured<T = f32> {
    pub budget_mib: usize,
    pub setup: Setup,
    /// One time per timed request.
    pub times: Vec<Duration>,
    /// Per timed request.
    pub counters: Counters,
    /// Per timed request: the sum of the durations of the `Reload` events.
    pub stall: Duration,
    /// Per timed request: the sum of the durations of the `Evict` events. See
    /// [`evicting`].
    pub evicting: Duration,
    /// Per timed request: the sum of the durations of the `Prefetch` events.
    /// See [`starting`].
    pub starting: Duration,
    /// Over the whole run, warmup included.
    pub peak_resident_bytes: usize,
    /// All the warmup requests together. Only the real-file tests read it: the
    /// first request after loading reloads every tensor it uses.
    pub warmup_reloads: u64,
    /// The output of the first timed request.
    pub first_output: Vec<T>,
    pub differences: Vec<Difference<T>>,
}

/// Runs one configuration on `mgr`, which holds the weights already: `warmup`
/// untimed requests, then `runs` timed ones. Only `request` is inside the
/// timer; `values` reads its output afterwards. `reference` is the output the
/// run that fits gave; without it (that run itself) the first timed output is
/// the reference for the rest.
pub fn measure<O, T: Bits>(
    mgr: &mut Manager,
    (budget_mib, setup): (usize, Setup),
    warmup: usize,
    runs: usize,
    reference: Option<&[T]>,
    mut request: impl FnMut(&mut Manager) -> Result<O, Box<dyn Error>>,
    mut values: impl FnMut(&O) -> Result<Vec<T>, Box<dyn Error>>,
) -> Result<Measured<T>, Box<dyn Error>> {
    let loaded = mgr.stats();
    for _ in 0..warmup {
        request(mgr)?;
    }
    let before = mgr.stats();
    let events_before = mgr.trace().events().len();

    let mut times = Vec::with_capacity(runs);
    let mut first_output: Option<Vec<T>> = None;
    let mut differences = Vec::new();
    for n in 0..runs {
        let start = Instant::now();
        let out = request(mgr)?;
        times.push(start.elapsed());
        // From here on nothing is timed.
        let values = values(&out)?;
        let want = reference.or(first_output.as_deref()).unwrap_or(&values);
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
                request: n,
                index,
                got,
                want,
            });
        }
        if first_output.is_none() {
            first_output = Some(values);
        }
    }
    let after = mgr.stats();
    let events = timed_events(mgr, events_before)?;
    let per_request = |sum: fn(&[Event]) -> Duration| sum(events) / runs as u32;
    Ok(Measured {
        budget_mib,
        setup,
        times,
        counters: Counters::per_request(&before, &after, runs),
        stall: per_request(stall),
        evicting: per_request(evicting),
        starting: per_request(starting),
        peak_resident_bytes: after.peak_resident_bytes,
        warmup_reloads: before.reloads - loaded.reloads,
        first_output: first_output.ok_or("no timed request")?,
        differences,
    })
}

pub const HEADER: [&str; 12] = [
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
    "Evicting (ms)",
    "Starting prefetches (ms)",
];

/// The table's rows, in the order of `results`. "Hidden" is for the
/// configurations that prefetch: against the lookahead run of the same budget
/// and the run that fits.
pub fn rows<T>(results: &[Measured<T>]) -> Vec<Vec<String>> {
    let median = |m: &Measured<T>| Summary::of(&m.times).median;
    results
        .iter()
        .map(|m| {
            let c = &m.counters;
            let ms = |d: Duration| format!("{:.1}", d.as_secs_f64() * 1000.0);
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
                ms(m.stall),
                hidden_cell,
                (m.peak_resident_bytes / MIB).to_string(),
                ms(m.evicting),
                ms(m.starting),
            ]
        })
        .collect()
}

/// The method, printed above the table. `timed` says what one request is,
/// `untimed` what is done to its output outside the timer, `order` what the
/// manager is told about accesses, and `scope` what the numbers are not.
pub fn notes(
    timed: &str,
    untimed: &str,
    order: &str,
    scope: &str,
    warmup: usize,
    runs: usize,
) -> String {
    format!(
        "- Timed: {timed} Every kernel is waited for, so the timer stops when the call returns.\n\
         - Not timed: loading and page-locking the weights, compiling the kernels, the {w} warmup \
         requests, and {untimed}.\n\
         - Each configuration is a new manager: {w} warmup requests, then {r} timed ones in the \
         same manager.\n\
         - {order}\n\
         - Reloads, MiB moved and prefetches are per timed request. Stall is the sum of the \
         durations of the `Reload` events per request: for a prefetched tensor, only what was \
         left of the wait. Peak resident is over the whole run.\n\
         - Evicting and Starting prefetches are the sums of the durations of the `Evict` and \
         `Prefetch` events per request, measured on the host like the stall: the time spent \
         evicting tensors once chosen, with any wait for a copy that an eviction needed, and the \
         time spent starting the prefetches' copies. Neither is part of the stall, and in these \
         runs the three never overlap, so they can be added. What is still left over is not in \
         any column: for example the manager's own work outside those events (choosing what to \
         evict and what to prefetch), and kernels slowed down by a copy.\n\
         - Hidden = (lookahead - prefetch) / (lookahead - fits) from the medians, the measure of \
         \"Overhead hidden\" in the README; \"none\" below 10%.\n\
         - {scope}",
        w = warmup,
        r = runs
    )
}

/// Everything printed once the configurations have run, and whether every
/// timed request had the bits of the run that fits. `flags` are the flags the
/// numbers come from.
pub fn report<T: Bits>(flags: &str, runs: usize, results: &[Measured<T>]) -> (String, bool) {
    // Writing to a `String` cannot fail.
    let mut out = String::new();
    let mut all_equal = true;
    for m in results {
        for d in &m.differences {
            all_equal = false;
            let _ = writeln!(
                out,
                "WRONG: {} MiB, {}: timed request {} differs from the run that fits at element {}: {:e} against {:e}",
                m.budget_mib, m.setup.label, d.request, d.index, d.got, d.want
            );
        }
    }
    let _ = writeln!(
        out,
        "\nGPU: (fill in)   Date: (fill in)   Commit: (fill in)   Flags: {flags}\n"
    );
    out.push_str(&table(&HEADER, &rows(results)));
    if all_equal {
        let _ = writeln!(
            out,
            "\nEvery timed request had the bits of the run that fits ({runs} requests per configuration)."
        );
    }
    (out, all_equal)
}

/// The directory `ARC_DIR` names.
pub fn arc_dir() -> Result<PathBuf, String> {
    std::env::var("ARC_DIR")
        .map(PathBuf::from)
        .map_err(|_| "set ARC_DIR to the directory holding ARC 1.0's files".to_string())
}

/// A benchmark's `main` once its arguments are parsed: exit status 2 for bad
/// arguments, 1 for an error or for a `run` that found a difference.
pub fn exit_code<A>(
    args: Result<A, String>,
    usage: &str,
    run: impl FnOnce(&A) -> Result<bool, Box<dyn Error>>,
) -> ExitCode {
    let args = match args {
        Ok(args) => args,
        Err(why) => {
            eprintln!("{why}\n{usage}");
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

/// The median, minimum and maximum of a set of timings.
#[derive(Debug, Clone, PartialEq)]
pub struct Summary {
    pub median: Duration,
    pub min: Duration,
    pub max: Duration,
}

impl Summary {
    /// Panics on an empty set: a run with no timed requests has no summary.
    pub fn of(times: &[Duration]) -> Self {
        assert!(!times.is_empty(), "no timings to summarize");
        let mut sorted = times.to_vec();
        sorted.sort();
        let mid = sorted.len() / 2;
        let median = if sorted.len().is_multiple_of(2) {
            (sorted[mid - 1] + sorted[mid]) / 2
        } else {
            sorted[mid]
        };
        Self {
            median,
            min: sorted[0],
            max: sorted[sorted.len() - 1],
        }
    }
}

/// Milliseconds with one decimal: `412.3 (398.0 to 440.2)`.
impl std::fmt::Display for Summary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ms = |d: Duration| d.as_secs_f64() * 1000.0;
        write!(
            f,
            "{:.1} ({:.1} to {:.1})",
            ms(self.median),
            ms(self.min),
            ms(self.max)
        )
    }
}

/// What the manager did per request, over the timed part of a run.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Counters {
    pub reloads: f64,
    pub to_device_mib: f64,
    pub to_host_mib: f64,
    pub prefetches: f64,
    pub prefetches_cancelled: f64,
}

impl Counters {
    /// The difference of two [`Stats`] taken `requests` requests apart,
    /// divided by `requests`.
    pub fn per_request(before: &Stats, after: &Stats, requests: usize) -> Self {
        assert!(requests > 0, "counters over no requests");
        let n = requests as f64;
        let mib = |after: u64, before: u64| (after - before) as f64 / MIB as f64 / n;
        let each = |after: u64, before: u64| (after - before) as f64 / n;
        Self {
            reloads: each(after.reloads, before.reloads),
            to_device_mib: mib(after.bytes_to_device, before.bytes_to_device),
            to_host_mib: mib(after.bytes_to_host, before.bytes_to_host),
            prefetches: each(after.prefetches, before.prefetches),
            prefetches_cancelled: each(after.prefetches_cancelled, before.prefetches_cancelled),
        }
    }
}

/// The events from position `events_before` of `mgr`'s trace on, to sum
/// durations from. A full trace stores no later event, so a sum would be too
/// low: that is an error, not a number. It stays full once it is, so events
/// dropped during the warmup mean that those of the timed requests were
/// dropped too.
pub fn timed_events(mgr: &Manager, events_before: usize) -> Result<&[Event], String> {
    let dropped = mgr.trace().dropped();
    if dropped > 0 {
        return Err(format!(
            "the manager's trace dropped {dropped} events, so the stall, eviction and prefetch \
             times cannot be summed: use fewer --runs or --warmup, or raise \
             Config::trace_capacity"
        ));
    }
    Ok(&mgr.trace().events()[events_before..])
}

/// The sum of the durations of the `Reload` events. For a tensor that was
/// prefetched, such an event covers only what was left of the copy when the
/// tensor was needed, so this is the time a request spent waiting for the
/// copy engine, not the time the copies took.
pub fn stall(events: &[Event]) -> Duration {
    total(events, |kind| kind == EventKind::Reload)
}

/// The sum of the durations of the `Evict` events: the time on the host that
/// evictions took, any copy to the host that one waited for included. An
/// evicted tensor whose prefetch was cancelled waits for that prefetch's copy
/// inside its `Evict` event too. Choosing the victim happens before the
/// event's clock starts, and planning the prefetches is in no event, so neither
/// is in any of the three.
///
/// Room is made before the clock of a `Reload` or `Prefetch` event starts, so
/// this time is in neither [`stall`] nor [`starting`]. That holds for a
/// manager with no `Config::host_limit_bytes`, as the benchmarks' are: under
/// a limit, an eviction that has to compact the host arena waits for the
/// prefetches in flight, and their `Reload` events fall inside its own.
pub fn evicting(events: &[Event]) -> Duration {
    total(events, |kind| matches!(kind, EventKind::Evict { .. }))
}

/// The sum of the durations of the `Prefetch` events: the time on the host that
/// starting the prefetches' copies took, not the time the copies took, and
/// not the evictions that made room for them.
pub fn starting(events: &[Event]) -> Duration {
    total(events, |kind| kind == EventKind::Prefetch)
}

/// The sum of the durations of the events whose kind `counted` accepts.
fn total(events: &[Event], counted: impl Fn(EventKind) -> bool) -> Duration {
    events
        .iter()
        .filter(|e| counted(e.kind))
        .map(|e| Duration::from_micros(e.duration_us))
        .sum()
}

/// The share of the overhead that a prefetch hid, as the README measures it
/// ("Overhead hidden"): `(no_prefetch - prefetch) / (no_prefetch - fits)`,
/// where `fits` is the same work with room for everything. `None` when there
/// was no overhead to hide, that is, when `no_prefetch` is not above `fits`.
pub fn hidden(no_prefetch: Duration, prefetch: Duration, fits: Duration) -> Option<f64> {
    if no_prefetch <= fits {
        return None;
    }
    let overhead = no_prefetch.as_secs_f64() - fits.as_secs_f64();
    Some((no_prefetch.as_secs_f64() - prefetch.as_secs_f64()) / overhead)
}

/// [`hidden`] for a table: "none" below 10% (and when it is negative),
/// "nothing to hide" for `None`, else a whole percent.
pub fn hidden_text(hidden: Option<f64>) -> String {
    match hidden {
        None => "nothing to hide".to_string(),
        Some(share) if share < 0.10 => "none".to_string(),
        Some(share) => format!("{:.0}%", share * 100.0),
    }
}

/// A count with no decimals when it is whole, else one, or two when one would
/// show a count that is not zero as "0.0".
pub fn count(x: f64) -> String {
    if (x - x.round()).abs() < 1e-9 {
        return format!("{}", x.round() as i64);
    }
    let one = format!("{x:.1}");
    if one == "0.0" { format!("{x:.2}") } else { one }
}

/// A Markdown table, one line per row, ending in a newline. Every row needs a
/// cell for each column.
pub fn table(header: &[&str], rows: &[Vec<String>]) -> String {
    let line = |cells: &[&str]| format!("| {} |\n", cells.join(" | "));
    let mut out = line(header);
    out.push_str(&format!("|{}\n", "---|".repeat(header.len())));
    for row in rows {
        assert_eq!(
            row.len(),
            header.len(),
            "a row needs a cell for each column: {row:?}"
        );
        out.push_str(&line(&row.iter().map(String::as_str).collect::<Vec<_>>()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tiermem::Hint;

    fn ms(values: &[u64]) -> Vec<Duration> {
        values.iter().map(|&v| Duration::from_millis(v)).collect()
    }

    #[test]
    fn the_median_of_an_odd_number_is_the_middle_one() {
        let s = Summary::of(&ms(&[440, 398, 412, 500, 399]));
        assert_eq!(s.median, Duration::from_millis(412));
        assert_eq!((s.min, s.max), (ms(&[398])[0], ms(&[500])[0]));
    }

    #[test]
    fn the_median_of_an_even_number_is_the_mean_of_the_middle_two() {
        let s = Summary::of(&ms(&[10, 40, 20, 30]));
        assert_eq!(s.median, Duration::from_millis(25));
    }

    #[test]
    fn one_timing_is_its_own_summary() {
        let s = Summary::of(&ms(&[7]));
        assert_eq!(
            (s.median, s.min, s.max),
            (ms(&[7])[0], ms(&[7])[0], ms(&[7])[0])
        );
    }

    #[test]
    #[should_panic(expected = "no timings")]
    fn no_timings_have_no_summary() {
        Summary::of(&[]);
    }

    #[test]
    fn a_summary_prints_in_milliseconds() {
        let s = Summary::of(&ms(&[398, 412, 440]));
        assert_eq!(s.to_string(), "412.0 (398.0 to 440.0)");
    }

    #[test]
    fn counters_are_the_difference_per_request() {
        let before = Stats {
            reloads: 10,
            bytes_to_device: 10 * MIB as u64,
            bytes_to_host: 2 * MIB as u64,
            prefetches: 4,
            prefetches_cancelled: 1,
            ..Stats::default()
        };
        let after = Stats {
            reloads: 140,
            bytes_to_device: 110 * MIB as u64,
            bytes_to_host: 2 * MIB as u64,
            prefetches: 24,
            prefetches_cancelled: 3,
            ..Stats::default()
        };
        let c = Counters::per_request(&before, &after, 20);
        assert_eq!(
            c,
            Counters {
                reloads: 6.5,
                to_device_mib: 5.0,
                to_host_mib: 0.0,
                prefetches: 1.0,
                prefetches_cancelled: 0.1,
            }
        );
    }

    fn event(kind: EventKind, duration_us: u64) -> Event {
        Event {
            kind,
            id: None,
            bytes: 0,
            start_us: 0,
            duration_us,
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
        assert_eq!(timed_events(&mgr, 0).map(stall), Ok(Duration::ZERO));

        mgr.ensure_resident(&[a]).unwrap(); // the reload is not stored
        let why = timed_events(&mgr, 1).unwrap_err();
        assert!(why.contains("dropped"), "{why}");
    }

    #[test]
    fn the_stall_adds_the_reloads_and_nothing_else() {
        let events = [
            event(EventKind::Reload, 1500),
            event(EventKind::Prefetch, 9000),
            event(EventKind::Reload, 500),
            event(
                EventKind::Evict {
                    spilled: true,
                    copied: false,
                },
                7000,
            ),
            event(EventKind::WriteBack, 3000),
        ];
        assert_eq!(stall(&events), Duration::from_micros(2000));
        assert_eq!(stall(&[]), Duration::ZERO);
    }

    #[test]
    fn evicting_and_starting_add_their_own_events_and_nothing_else() {
        let evict = |copied| EventKind::Evict {
            spilled: true,
            copied,
        };
        let events = [
            event(EventKind::Reload, 1500),
            event(EventKind::Prefetch, 9000),
            event(EventKind::Prefetch, 250),
            event(evict(false), 40),
            event(evict(true), 60),
        ];
        assert_eq!(evicting(&events), Duration::from_micros(100));
        assert_eq!(starting(&events), Duration::from_micros(9250));
        assert_eq!(stall(&events), Duration::from_micros(1500));
    }

    #[test]
    fn a_measurement_takes_its_three_times_from_the_timed_requests_events() {
        // Room for two of three tensors, so every request evicts, prefetches
        // and reloads.
        let mut mgr = Manager::new(Config::new(2 * size_of::<f32>(), Policy::EvictLru));
        let [a, b, c] =
            [(); 3].map(|()| mgr.register_host(&[1.0f32], &[1], Hint::Evictable).unwrap());
        let (warmup, runs) = (2, 5);
        let (mut calls, mut timed_from) = (0, 0);
        let m = measure(
            &mut mgr,
            (768, LOOKAHEAD),
            warmup,
            runs,
            None,
            |mgr| {
                if calls == warmup {
                    timed_from = mgr.trace().events().len();
                }
                calls += 1;
                mgr.ensure_resident(&[a])?;
                mgr.prefetch(&[b])?;
                mgr.ensure_resident(&[b])?;
                mgr.ensure_resident(&[c])?;
                Ok(())
            },
            |()| Ok(vec![0.0f32]),
        )
        .unwrap();

        let events = &mgr.trace().events()[timed_from..];
        for kind in [EventKind::Reload, EventKind::Prefetch] {
            assert!(events.iter().any(|e| e.kind == kind), "no {kind:?}");
        }
        assert!(
            events
                .iter()
                .any(|e| matches!(e.kind, EventKind::Evict { .. })),
            "nothing was evicted"
        );
        let per_request = |total: Duration| total / runs as u32;
        assert_eq!(m.stall, per_request(stall(events)));
        assert_eq!(m.evicting, per_request(evicting(events)));
        assert_eq!(m.starting, per_request(starting(events)));
    }

    fn secs(s: f64) -> Duration {
        Duration::from_secs_f64(s)
    }

    #[test]
    fn hidden_is_measured_as_in_the_readme() {
        // The README's 8-kernel row: 1.87 s without prefetch, 1.38 s with,
        // 0.97 s when it fits: about half.
        let h = hidden(secs(1.87), secs(1.38), secs(0.97)).unwrap();
        assert!((h - 0.5444).abs() < 1e-3, "{h}");
        // Everything hidden, and nothing hidden.
        assert_eq!(hidden(secs(2.0), secs(1.0), secs(1.0)), Some(1.0));
        assert_eq!(hidden(secs(2.0), secs(2.0), secs(1.0)), Some(0.0));
    }

    #[test]
    fn hidden_has_no_value_when_there_was_nothing_to_hide() {
        // The two times are equal, or the run that does not fit was faster.
        assert_eq!(hidden(secs(1.0), secs(0.5), secs(1.0)), None);
        assert_eq!(hidden(secs(0.9), secs(0.5), secs(1.0)), None);
    }

    #[test]
    fn hidden_text_says_none_below_ten_percent() {
        assert_eq!(hidden_text(None), "nothing to hide");
        assert_eq!(hidden_text(Some(0.05)), "none");
        assert_eq!(hidden_text(Some(-0.3)), "none");
        assert_eq!(hidden_text(Some(0.0999)), "none");
        assert_eq!(hidden_text(Some(0.10)), "10%");
        assert_eq!(hidden_text(Some(0.5444)), "54%");
        assert_eq!(hidden_text(Some(1.12)), "112%");
    }

    #[test]
    fn a_count_has_a_decimal_only_when_it_is_not_whole() {
        assert_eq!(count(65.0), "65");
        assert_eq!(count(0.0), "0");
        assert_eq!(count(0.5), "0.5");
        assert_eq!(count(3.26), "3.3");
    }

    #[test]
    fn a_small_count_is_not_shown_as_zero() {
        assert_eq!(count(0.04), "0.04");
        assert_eq!(count(0.05), "0.1");
    }

    #[test]
    fn a_table_has_a_header_a_rule_and_a_line_per_row() {
        let rows = vec![
            vec!["768".to_string(), "lookahead".to_string()],
            vec!["512".to_string(), "LRU".to_string()],
        ];
        assert_eq!(
            table(&["Budget (MiB)", "Configuration"], &rows),
            "| Budget (MiB) | Configuration |\n|---|---|\n| 768 | lookahead |\n| 512 | LRU |\n"
        );
    }

    /// What a configuration measured, with outputs of `differences`.
    fn measured(setup: Setup, differences: Vec<Difference>) -> Measured {
        Measured {
            budget_mib: 768,
            setup,
            times: ms(&[10]),
            counters: Counters {
                reloads: 0.0,
                to_device_mib: 0.0,
                to_host_mib: 0.0,
                prefetches: 0.0,
                prefetches_cancelled: 0.0,
            },
            stall: Duration::ZERO,
            evicting: Duration::ZERO,
            starting: Duration::ZERO,
            peak_resident_bytes: MIB,
            warmup_reloads: 0,
            first_output: vec![],
            differences,
        }
    }

    #[test]
    fn a_report_is_the_flags_line_the_table_and_that_the_bits_were_equal() {
        let results = [measured(LRU, vec![])];
        let (out, all_equal) = report("--runs 7", 7, &results);
        assert!(all_equal);
        assert_eq!(
            out,
            format!(
                "\nGPU: (fill in)   Date: (fill in)   Commit: (fill in)   Flags: --runs 7\n\n\
                 {}\nEvery timed request had the bits of the run that fits \
                 (7 requests per configuration).\n",
                table(&HEADER, &rows(&results))
            )
        );
    }

    #[test]
    fn a_report_names_every_difference_first_and_does_not_claim_equal_bits() {
        let difference = |request| Difference {
            request,
            index: 3,
            got: 1.5,
            want: -2.0,
        };
        let results = [measured(LRU, vec![difference(0), difference(4)])];
        let (out, all_equal) = report("--runs 7", 7, &results);
        assert!(!all_equal);
        assert!(
            out.starts_with(
                "WRONG: 768 MiB, LRU: timed request 0 differs from the run that fits at \
                 element 3: 1.5e0 against -2e0\nWRONG: 768 MiB, LRU: timed request 4 "
            ),
            "{out}"
        );
        assert!(!out.contains("Every timed request"), "{out}");
        assert!(out.ends_with(&table(&HEADER, &rows(&results))), "{out}");
    }

    /// [`measure`] on requests that only count themselves: request `n`, from 1
    /// and warmup included, gives `output(n)`. No tensor, so no GPU.
    fn counted(
        warmup: usize,
        runs: usize,
        reference: Option<&[f64]>,
        output: impl Fn(u32) -> Vec<f64>,
    ) -> (u32, Result<Measured<f64>, Box<dyn Error>>) {
        let mut mgr = manager(1, FITS);
        let mut calls = 0;
        let out = measure(
            &mut mgr,
            (512, LRU),
            warmup,
            runs,
            reference,
            |_| {
                calls += 1;
                Ok(calls)
            },
            |&n| Ok(output(n)),
        );
        (calls, out)
    }

    #[test]
    fn the_warmup_requests_are_neither_timed_nor_compared() {
        // The two warmup requests give other values than the timed ones.
        let (calls, m) = counted(2, 3, None, |n| vec![if n <= 2 { 9.0 } else { 1.0 }]);
        let m = m.unwrap();
        assert_eq!(calls, 5);
        assert_eq!((m.budget_mib, m.setup), (512, LRU));
        assert_eq!(m.times.len(), 3);
        assert_eq!(m.first_output, [1.0]);
        assert_eq!(m.differences, []);
    }

    #[test]
    fn without_a_reference_the_first_timed_output_is_it() {
        let (_, m) = counted(1, 3, None, |n| vec![0.5, f64::from(n == 3)]);
        let m = m.unwrap();
        // Request 3 is the second timed one.
        assert_eq!(
            m.differences,
            [Difference {
                request: 1,
                index: 1,
                got: 1.0,
                want: 0.0
            }]
        );
    }

    #[test]
    fn with_a_reference_every_timed_request_is_held_to_it() {
        let (_, m) = counted(1, 2, Some(&[2.0]), |_| vec![1.0]);
        let requests: Vec<usize> = m.unwrap().differences.iter().map(|d| d.request).collect();
        assert_eq!(requests, [0, 1]);
    }

    #[test]
    fn an_output_of_another_length_than_the_reference_is_an_error() {
        let (_, m) = counted(1, 2, Some(&[1.0, 2.0]), |_| vec![1.0]);
        let why = m.err().expect("one value against two").to_string();
        assert_eq!(why, "the output has 1 values, the reference 2");
    }

    #[test]
    fn equal_outputs_have_no_difference_also_when_they_are_nan() {
        assert_eq!(
            first_difference(&[1.0f32, f32::NAN], &[1.0, f32::NAN]),
            None
        );
        assert_eq!(
            first_difference(&[1.0f64, f64::NAN], &[1.0, f64::NAN]),
            None
        );
    }

    #[test]
    fn an_f64_differs_in_a_bit_an_f32_would_not_hold() {
        let want = 1.0f64;
        let got = f64::from_bits(want.to_bits() + 1);
        assert_eq!(first_difference(&[got], &[want]), Some((0, got, want)));
        assert_eq!(first_difference(&[0.0f64], &[-0.0]), Some((0, 0.0, -0.0)));
    }

    #[test]
    #[should_panic(expected = "cell")]
    fn a_row_with_a_missing_cell_is_refused() {
        table(&["a", "b"], &[vec!["1".to_string()]]);
    }
}
