//! Helpers for the real-file tests: ARC's weights in a manager, and the
//! tensors `tools/arc_reference.py` saved.

#![allow(dead_code)]

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::Arc;

use cutile::api;
use cutile::prelude::*;
use tiermem::{Config, EventKind, Manager, Policy, TensorId};
use weights::arc::{self, ArcWeights};
use weights::{Element, HeaderTensor, read_header};

/// The 23 token ids of the reference; the same list is in
/// `tools/arc_reference.py`.
pub const IDS: [i32; 23] = [
    760, 6511, 314, 9338, 369, 11, 248044, 1024, 77, 130000, 42, 9, 200001, 5, 3333, 18, 99999, 2,
    248319, 0, 4096, 65535, 12345,
];

/// [`IDS`] over and over, `len` of them.
pub fn ids_repeated(len: usize) -> Vec<i32> {
    IDS.iter().copied().cycle().take(len).collect()
}

/// Room for every tensor of the three files.
pub const EVERYTHING: usize = 4 << 30;

/// The relative error limit: the largest difference over the largest
/// magnitude in the reference tensor.
pub const LIMIT: f64 = 1e-4;

fn env_path(name: &str, what: &str) -> PathBuf {
    PathBuf::from(std::env::var(name).unwrap_or_else(|_| panic!("set {name} to {what}")))
}

pub fn load_arc(budget: usize) -> (Manager, ArcWeights) {
    load_arc_with(Config::new(budget, Policy::EvictLookahead))
}

/// ARC's weights in a new manager with `config`: every one on the host,
/// nothing on the device.
pub fn load_arc_with(config: Config) -> (Manager, ArcWeights) {
    let dir = env_path("ARC_DIR", "the directory holding ARC 1.0's files");
    let mut m = Manager::new(config);
    let arc = arc::load(&mut m, &dir).expect("load ARC");
    (m, arc)
}

/// A prefetch depth of two layers: a layer has at most 14 tensors, so every
/// tensor after a pass's first stage comes into the window before the pass asks
/// for it.
pub const PREFETCH_DEPTH: usize = 28;

/// Checks a pass's trace against `order`, the order it should have declared its
/// weights in. The pass must be the only one `m` has run, with room for all of
/// it and a depth of [`PREFETCH_DEPTH`]. Its first stage, `order[..first_stage]`,
/// is asked for before anything can be prefetched; every later tensor has to be
/// prefetched once, in order, and nothing else may be brought to the device.
///
/// It sees what was prefetched, which follows the declared list, and what was
/// reloaded. It does not see whether the first stage was declared, a second
/// declaration of a tensor already on the device, or two neighbouring later
/// stages asked for the other way round (the window holds both).
pub fn assert_plan_followed(m: &Manager, order: &[TensorId], first_stage: usize) {
    let trace = m.trace();
    assert_eq!(trace.dropped(), 0, "the trace is incomplete");
    let prefetched: Vec<TensorId> = trace
        .events()
        .iter()
        .filter(|e| e.kind == EventKind::Prefetch)
        .map(|e| e.id.expect("a prefetch names its tensor"))
        .collect();
    let later = &order[first_stage..];
    for (n, (got, want)) in prefetched.iter().zip(later).enumerate() {
        assert_eq!(
            got,
            want,
            "prefetch {n} is not the tensor at position {} of the order",
            first_stage + n
        );
    }
    assert_eq!(prefetched.len(), later.len(), "number of prefetches");

    let mut declared = order[..first_stage].to_vec();
    for event in trace.events() {
        match event.kind {
            EventKind::Prefetch => declared.extend(event.id),
            EventKind::Reload => {
                let id = event.id.expect("a reload names its tensor");
                assert!(
                    declared.contains(&id),
                    "{id:?} was reloaded with no prefetch before it (position in the order: {:?})",
                    order.iter().position(|&o| o == id)
                );
            }
            _ => {}
        }
    }
    assert_eq!(m.stats().prefetches_cancelled, 0, "cancelled prefetches");
}

pub struct Reference {
    file: File,
    tensors: HashMap<String, HeaderTensor>,
}

impl Reference {
    /// Opens `$ARC_REF` and checks that it was made from [`IDS`].
    pub fn open() -> Self {
        let mut reference =
            Self::open_unchecked("ARC_REF", "the file tools/arc_reference.py wrote");
        let ids = reference.token_ids("ids");
        assert_eq!(ids, IDS, "the reference was made from other token ids");
        reference
    }

    /// Opens the file the environment variable `var` names, whatever it was
    /// made from. `what` says what the variable should hold.
    pub fn open_unchecked(var: &str, what: &str) -> Self {
        let mut file = File::open(env_path(var, what)).expect("open the reference");
        let len = file.metadata().unwrap().len();
        let tensors = read_header(&mut file, len)
            .expect("reference header")
            .into_iter()
            .map(|t| (t.name.clone(), t))
            .collect();
        Reference { file, tensors }
    }

    /// Whether the file has a tensor called `name`.
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// An I64 tensor's values.
    pub fn i64s(&mut self, name: &str) -> Vec<i64> {
        self.bytes(name, Element::I64)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| i64::from_le_bytes(b))
            .collect()
    }

    /// An I64 tensor's values as token ids.
    pub fn token_ids(&mut self, name: &str) -> Vec<i32> {
        self.i64s(name)
            .into_iter()
            .map(|id| i32::try_from(id).expect("a token id"))
            .collect()
    }

    /// An F64 tensor's values.
    pub fn f64s(&mut self, name: &str) -> Vec<f64> {
        self.bytes(name, Element::F64)
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| f64::from_le_bytes(b))
            .collect()
    }

    fn bytes(&mut self, name: &str, element: Element) -> Vec<u8> {
        let t = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("the reference has no tensor {name}"));
        assert_eq!(t.element, element, "{name}");
        self.file.seek(SeekFrom::Start(t.start)).unwrap();
        let mut out = vec![0u8; t.bytes];
        self.file.read_exact(&mut out).unwrap();
        out
    }

    /// An F32 tensor's values and shape.
    pub fn values(&mut self, name: &str) -> (Vec<f32>, Vec<usize>) {
        let values = self
            .bytes(name, Element::F32)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect();
        (values, self.tensors[name].shape.clone())
    }

    /// An F32 tensor on the device.
    pub fn tensor(&mut self, name: &str) -> Tensor<f32> {
        let (values, shape) = self.values(name);
        upload(values, &shape)
    }

    /// Compares `got` with the saved tensor `name`; see [`compare`].
    pub fn check(&mut self, label: &str, got: &Tensor<f32>, name: &str) -> f64 {
        let (want, shape) = self.values(name);
        let got_shape: Vec<usize> = got.shape().iter().map(|&d| d as usize).collect();
        assert_eq!(got_shape, shape, "{label}: shape");
        compare(label, &host(got), &want)
    }
}

pub fn upload<T: DType>(values: Vec<T>, shape: &[usize]) -> Tensor<T> {
    api::copy_host_vec_to_device(&Arc::new(values))
        .sync()
        .expect("upload")
        .reshape(shape)
        .expect("reshape")
}

pub fn host<T: DType>(t: &Tensor<T>) -> Vec<T> {
    t.dup().to_host_vec().sync().expect("read back")
}

/// Prints the largest absolute error and that error over the largest
/// magnitude in `want`, and fails if the latter is above [`LIMIT`]. A NaN
/// fails.
pub fn compare(label: &str, got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len(), "{label}: length");
    let mut err = 0.0f64;
    let mut max = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let d = (f64::from(g) - f64::from(w)).abs();
        assert!(!d.is_nan(), "{label}: NaN");
        err = err.max(d);
        max = max.max(f64::from(w).abs());
    }
    let relative = err / max.max(f64::MIN_POSITIVE);
    println!("{label}: max error {err:.3e}, relative {relative:.3e} (largest value {max:.3e})");
    assert!(
        relative <= LIMIT,
        "{label}: relative error {relative:.3e} is above {LIMIT:e}"
    );
    relative
}
