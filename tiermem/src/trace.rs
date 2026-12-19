//! A timeline of manager activity, exportable as Chrome trace JSON for
//! Perfetto (ui.perfetto.dev) or chrome://tracing.

use crate::TensorId;
use std::fmt::Write as _;
use std::io;
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Admit,
    AdmitFailed,
    /// A tensor registered from host memory, without touching the device.
    AdmitHost,
    Evict {
        /// The contents were kept in host RAM rather than dropped.
        spilled: bool,
        /// They were copied off the device; false when a clean host copy
        /// was reused.
        copied: bool,
    },
    /// A reload awaited by the caller. For a prefetched tensor this covers
    /// only the wait for what was left of the copy.
    Reload,
    /// A reload submitted to the copy stream without waiting.
    Prefetch,
    /// A copy to the host submitted without waiting; the tensor stays
    /// resident.
    WriteBack,
    Reconstruct,
    Pressure,
    /// The automatic prefetch after an access failed; the access did not.
    PrefetchFailed,
    /// Resident bytes after a change; `bytes` holds the new total.
    Resident,
}

impl EventKind {
    fn name(self) -> &'static str {
        match self {
            EventKind::Admit => "admit",
            EventKind::AdmitFailed => "admit_failed",
            EventKind::AdmitHost => "admit_host",
            EventKind::Evict {
                spilled: true,
                copied: true,
            } => "evict_spill",
            EventKind::Evict {
                spilled: true,
                copied: false,
            } => "evict_clean",
            EventKind::Evict { spilled: false, .. } => "evict_drop",
            EventKind::Reload => "reload",
            EventKind::Prefetch => "prefetch",
            EventKind::WriteBack => "write_back",
            EventKind::Reconstruct => "reconstruct",
            EventKind::Pressure => "pressure",
            EventKind::PrefetchFailed => "prefetch_failed",
            EventKind::Resident => "resident_bytes",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Event {
    pub kind: EventKind,
    pub id: Option<TensorId>,
    pub bytes: usize,
    /// Microseconds since the manager was created.
    pub start_us: u64,
    /// Zero for instant and counter events.
    pub duration_us: u64,
}

#[derive(Debug)]
pub struct Trace {
    origin: Instant,
    events: Vec<Event>,
    capacity: usize,
    dropped: u64,
}

impl Trace {
    pub(crate) fn new(origin: Instant, capacity: usize) -> Self {
        Self {
            origin,
            events: Vec::new(),
            capacity,
            dropped: 0,
        }
    }

    pub fn events(&self) -> &[Event] {
        &self.events
    }

    /// How many events were not stored because the trace was full (see
    /// [`Config::trace_capacity`](crate::Config::trace_capacity)).
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    pub(crate) fn clear(&mut self) {
        self.events.clear();
        self.dropped = 0;
    }

    /// Stores `event` if there is room. A full trace keeps what it has, so
    /// that positions in [`Trace::events`] stay valid.
    fn push(&mut self, event: Event) {
        if self.events.len() < self.capacity {
            self.events.push(event);
        } else {
            self.dropped += 1;
        }
    }

    pub(crate) fn now(&self) -> u64 {
        self.origin.elapsed().as_micros() as u64
    }

    pub(crate) fn span(
        &mut self,
        kind: EventKind,
        id: Option<TensorId>,
        bytes: usize,
        start_us: u64,
    ) {
        let duration_us = self.now().saturating_sub(start_us);
        self.push(Event {
            kind,
            id,
            bytes,
            start_us,
            duration_us,
        });
    }

    pub(crate) fn instant(&mut self, kind: EventKind, id: Option<TensorId>, bytes: usize) {
        let start_us = self.now();
        self.push(Event {
            kind,
            id,
            bytes,
            start_us,
            duration_us: 0,
        });
    }

    pub(crate) fn counter(&mut self, resident_bytes: usize) {
        self.instant(EventKind::Resident, None, resident_bytes);
    }

    /// The events as Chrome trace JSON. If the trace dropped any, their number
    /// is at the top level as `otherData.dropped_events`, which the format
    /// keeps for data about the trace.
    pub fn to_chrome_json(&self) -> String {
        let mut out = String::from("{\"traceEvents\":[\n");
        for (i, e) in self.events.iter().enumerate() {
            if i > 0 {
                out.push_str(",\n");
            }
            let name = e.kind.name();
            let ts = e.start_us;
            match e.kind {
                EventKind::Resident => write!(
                    out,
                    r#"{{"name":"{name}","ph":"C","ts":{ts},"pid":0,"args":{{"MiB":{:.1}}}}}"#,
                    e.bytes as f64 / (1024.0 * 1024.0)
                ),
                EventKind::Pressure | EventKind::AdmitFailed | EventKind::PrefetchFailed => write!(
                    out,
                    r#"{{"name":"{name}","ph":"i","s":"p","ts":{ts},"pid":0,"tid":0,"args":{{"bytes":{}}}}}"#,
                    e.bytes
                ),
                _ => {
                    let id = e.id.map_or(-1, |TensorId(n)| n as i64);
                    write!(
                        out,
                        r#"{{"name":"{name}","ph":"X","ts":{ts},"dur":{},"pid":0,"tid":0,"args":{{"id":{id},"bytes":{}}}}}"#,
                        e.duration_us, e.bytes
                    )
                }
            }
            .unwrap();
        }
        out.push_str("\n]");
        if self.dropped > 0 {
            write!(
                out,
                ",\n\"otherData\":{{\"dropped_events\":{}}}",
                self.dropped
            )
            .unwrap();
        }
        out.push_str("}\n");
        out
    }

    pub fn write_chrome_trace(&self, path: impl AsRef<Path>) -> io::Result<()> {
        std::fs::write(path, self.to_chrome_json())
    }
}
