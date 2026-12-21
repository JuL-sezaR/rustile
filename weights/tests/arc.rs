//! ARC 1.0's real weight files through the manager. Needs a GPU and the files
//! of release `20261111` (see `docs/design/arc-weights.md`, "Download"), so it
//! is ignored by default. Run it with:
//!
//! ```sh
//! ARC_DIR=$HOME/models/arc-1.0-20261111 \
//!   cargo test --release -p weights --test arc -- --ignored --nocapture
//! ```

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use cutile::half::bf16;
use cutile::prelude::*;
use tiermem::{Config, Hint, Manager, Policy, TensorId};
use weights::arc::{self, ArcWeights, EMBEDDING, MODEL, NORM, POINTER, UPPER};
use weights::{Element, LoadedTensor, read_header};

const BUDGET: usize = 768 << 20;

/// A tensor's values on the device, as little-endian bytes.
fn device_bytes(m: &Manager, t: &LoadedTensor) -> Vec<u8> {
    fn get<T: DType, const N: usize>(m: &Manager, id: TensorId, le: fn(T) -> [u8; N]) -> Vec<u8> {
        let values: Vec<T> = m
            .tensor::<T>(id)
            .unwrap()
            .dup()
            .to_host_vec()
            .sync()
            .unwrap();
        values.into_iter().flat_map(le).collect()
    }
    let id = t.id.unwrap();
    match t.element {
        Element::BF16 => get(m, id, bf16::to_le_bytes),
        Element::F32 => get(m, id, f32::to_le_bytes),
        Element::F64 => get(m, id, f64::to_le_bytes),
        Element::I64 => get(m, id, i64::to_le_bytes),
        Element::U8 => get(m, id, |v: u8| [v]),
    }
}

/// The F32 values in `bytes` as BF16's bytes, rounded to nearest with ties to
/// even by integer arithmetic, so that it shares nothing with the loader. Says
/// nothing about NaN. The reference script checks `torch`'s rounding of every
/// rounded upper weight against the same formula.
fn round_to_bf16(bytes: &[u8]) -> Vec<u8> {
    let (values, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty());
    values
        .iter()
        .flat_map(|&v| {
            let x = u32::from_le_bytes(v);
            let rounded = x.wrapping_add(0x7FFF + ((x >> 16) & 1)) >> 16;
            (rounded as u16).to_le_bytes()
        })
        .collect()
}

/// Reads tensors' bytes straight from the file, by name.
struct FileBytes {
    file: File,
    spans: HashMap<String, (Element, u64, usize)>,
}

impl FileBytes {
    fn open(path: &Path) -> Self {
        let mut file = File::open(path).unwrap();
        let len = file.metadata().unwrap().len();
        let spans = read_header(&mut file, len)
            .unwrap()
            .into_iter()
            .map(|t| (t.name, (t.element, t.start, t.bytes)))
            .collect();
        FileBytes { file, spans }
    }

    /// The element type the file holds `name` as.
    fn element(&self, name: &str) -> Element {
        self.spans[name].0
    }

    fn read(&mut self, name: &str) -> Vec<u8> {
        let (_, start, bytes) = self.spans[name];
        self.file.seek(SeekFrom::Start(start)).unwrap();
        let mut out = vec![0u8; bytes];
        self.file.read_exact(&mut out).unwrap();
        out
    }
}

/// Makes `group` resident, then checks each of its tensors byte for byte: the
/// file's bytes, rounded first if the tensor was loaded as BF16 from F32.
fn check_group(m: &mut Manager, file: &mut FileBytes, group: &[&LoadedTensor]) {
    let ids: Vec<TensorId> = group.iter().map(|t| t.id.unwrap()).collect();
    m.ensure_resident(&ids).unwrap();
    for t in group {
        let mut want = file.read(&t.name);
        if (file.element(&t.name), t.element) == (Element::F32, Element::BF16) {
            want = round_to_bf16(&want);
        }
        let got = device_bytes(m, t);
        assert_eq!(got.len(), want.len(), "{}: length", t.name);
        if let Some(i) = got.iter().zip(&want).position(|(a, b)| a != b) {
            panic!(
                "{}: byte {i} differs ({} against {})",
                t.name, got[i], want[i]
            );
        }
    }
}

fn layer(arc: &ArcWeights, i: usize) -> Vec<&LoadedTensor> {
    let ids = arc.layer(i);
    let tensors = if i < 12 { &arc.model } else { &arc.upper };
    tensors
        .iter()
        .filter(|t| t.id.is_some_and(|id| ids.contains(&id)))
        .collect()
}

#[test]
#[ignore = "needs ARC 1.0's weight files; set ARC_DIR"]
fn arc_weights_round_trip_under_a_budget() {
    let dir = PathBuf::from(
        std::env::var("ARC_DIR")
            .expect("set ARC_DIR to the directory holding ARC 1.0's files (release 20261111)"),
    );
    let mut m = Manager::new(Config::new(BUDGET, Policy::EvictLru));
    let arc = arc::load(&mut m, &dir).unwrap();

    // The counts read from the headers on 2026-12-03.
    assert_eq!(
        (arc.model.len(), arc.upper.len(), arc.pointer.len()),
        (421, 159, 3)
    );
    let all = || arc.model.iter().chain(&arc.upper).chain(&arc.pointer);
    assert_eq!(all().filter(|t| t.id.is_some()).count(), 581);
    let mut empty: Vec<&LoadedTensor> = all().filter(|t| t.id.is_none()).collect();
    empty.sort_by(|a, b| a.name.cmp(&b.name));
    let empty: Vec<(&str, Element, &[usize])> = empty
        .iter()
        .map(|t| (t.name.as_str(), t.element, t.shape.as_slice()))
        .collect();
    assert_eq!(
        empty,
        [
            ("stage_one.ens_draws", Element::I64, &[0][..]),
            ("stage_one.ens_owner", Element::I64, &[0][..]),
        ]
    );
    assert_eq!(
        arc.find(POINTER, "log_scale").unwrap().shape,
        [] as [usize; 0]
    );
    // The upper layers are BF16, all but their linear attention rates and
    // mixer norms; the pointer stays F32.
    let f32_upper: Vec<&LoadedTensor> = arc
        .upper
        .iter()
        .filter(|t| t.element == Element::F32)
        .collect();
    assert_eq!(f32_upper.len(), 18);
    assert!(f32_upper.iter().all(|t| {
        t.name.ends_with("linear_attn.A_log") || t.name.ends_with("linear_attn.norm.weight")
    }));
    assert_eq!(
        arc.upper
            .iter()
            .filter(|t| t.element == Element::BF16)
            .count(),
        141
    );
    assert!(arc.pointer.iter().all(|t| t.element == Element::F32));
    let bytes = |tensors: &[&LoadedTensor]| -> usize {
        tensors
            .iter()
            .map(|t| t.shape.iter().product::<usize>() * t.element.size())
            .sum()
    };
    assert_eq!(bytes(&f32_upper), 5_184);
    assert_eq!(bytes(&arc.upper.iter().collect::<Vec<_>>()), 498_114_912);
    for i in 0..24 {
        let want = if i % 4 == 3 { 11 } else { 14 };
        assert_eq!(arc.layer(i).len(), want, "layer {i}");
    }
    let s = m.stats();
    assert_eq!(s.resident_bytes, 0);
    assert_eq!(s.spilled_bytes, 1_792_787_844);
    assert_eq!(s.host_bytes, 1_792_787_844);
    let hot: Vec<_> = m
        .snapshot()
        .entries
        .into_iter()
        .filter(|e| e.hint == Hint::Hot)
        .collect();
    assert_eq!(hot.len(), 181);
    assert_eq!(hot.iter().map(|e| e.bytes).sum::<usize>(), 501_321_656);

    let mut model = FileBytes::open(&dir.join(MODEL));
    let mut upper = FileBytes::open(&dir.join(UPPER));
    let mut pointer = FileBytes::open(&dir.join(POINTER));
    check_group(&mut m, &mut model, &[arc.find(MODEL, EMBEDDING).unwrap()]);
    for i in 0..12 {
        check_group(&mut m, &mut model, &layer(&arc, i));
    }
    check_group(&mut m, &mut model, &[arc.find(MODEL, NORM).unwrap()]);
    let signals: Vec<&LoadedTensor> = arc
        .model
        .iter()
        .filter(|t| t.name.starts_with("signals."))
        .collect();
    assert_eq!(signals.len(), 21);
    check_group(&mut m, &mut model, &signals);
    for i in 12..24 {
        check_group(&mut m, &mut upper, &layer(&arc, i));
    }
    let pointer_tensors: Vec<&LoadedTensor> = arc.pointer.iter().collect();
    check_group(&mut m, &mut pointer, &pointer_tensors);
    // The rest of the model file: the vision tower and the routing heads,
    // which hold every F64, I64 and U8 tensor. Not part of a text request,
    // but every byte should come back.
    for prefix in ["model.visual.", "stage_one.", "stage_two."] {
        let group: Vec<&LoadedTensor> = arc
            .model
            .iter()
            .filter(|t| t.name.starts_with(prefix) && t.id.is_some())
            .collect();
        check_group(&mut m, &mut model, &group);
    }

    for e in &hot {
        assert!(m.is_resident(e.id), "a Hot tensor was evicted");
    }
    assert!(!m.is_resident(arc.embedding().expect("table")));
    let s = m.stats();
    assert!(s.evictions > 0);
    assert_eq!(s.bytes_to_host, 0, "every eviction reused the host copy");
    // Every registered tensor was copied to the device exactly once.
    assert_eq!(s.reloads, 581);
    assert_eq!(s.bytes_to_device, 1_792_787_844);
    assert!(s.peak_resident_bytes <= BUDGET, "{}", s.peak_resident_bytes);
    println!("pinned_bytes        {}", s.pinned_bytes);
    println!("pin_time            {:?}", s.pin_time);
    println!("evictions           {}", s.evictions);
    println!("clean_evictions     {}", s.clean_evictions);
    println!("reloads             {}", s.reloads);
    println!("bytes_to_device     {}", s.bytes_to_device);
    println!("peak_resident_bytes {}", s.peak_resident_bytes);
}
