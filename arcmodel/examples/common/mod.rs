//! What the benchmark programs of this crate share: the median, minimum and
//! maximum of a set of timings, a run's counters per request, the stall read
//! from the manager's trace, the "overhead hidden" measure of the README, and
//! a Markdown table.
//!
//! `trunkbench` (the trunk alone) uses it, and so will `questionbench` (the
//! whole model). It holds no model code and times nothing itself.

#![allow(dead_code)]

use std::time::Duration;

use tiermem::{Event, EventKind, Stats};

pub const MIB: usize = 1 << 20;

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

/// The sum of the durations of the `Reload` events. For a tensor that was
/// prefetched, such an event covers only what was left of the copy when the
/// tensor was needed, so this is the time a request spent waiting for the
/// copy engine, not the time the copies took.
pub fn stall(events: &[Event]) -> Duration {
    events
        .iter()
        .filter(|e| e.kind == EventKind::Reload)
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

    #[test]
    #[should_panic(expected = "cell")]
    fn a_row_with_a_missing_cell_is_refused() {
        table(&["a", "b"], &[vec!["1".to_string()]]);
    }
}
