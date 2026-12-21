//! `load_file` into a manager. Needs a GPU.

mod common;

use std::collections::HashMap;

use common::{Spec, le, safetensors_bytes, write_file};
use cutile::api;
use cutile::half::bf16;
use cutile::prelude::*;
use tiermem::{Config, Hint, Manager, Policy, TensorId, TierError};
use weights::{Element, LoadError, load_file, load_file_as};

fn evictable(_: &str) -> Hint {
    Hint::Evictable
}

fn read_back<T: DType>(m: &Manager, id: TensorId) -> Vec<T> {
    m.tensor::<T>(id)
        .unwrap()
        .dup()
        .to_host_vec()
        .sync()
        .unwrap()
}

/// Values of every supported type, negatives too, and the file holding them.
struct Mixed {
    bf16: Vec<bf16>,
    f32: Vec<f32>,
    f64: Vec<f64>,
    i64: Vec<i64>,
    u8: Vec<u8>,
    scalar: f32,
}

impl Mixed {
    fn new() -> Self {
        Mixed {
            bf16: (0..15).map(|i| bf16::from_f32(i as f32 - 7.5)).collect(),
            f32: (0..7).map(|i| i as f32 * -1.25 + 0.5).collect(),
            f64: vec![-1.0e300, 2.5, -3.125, 1.0e-300],
            i64: vec![i64::MIN, -1, 1 << 40, i64::MAX],
            u8: (0..9).map(|i| i * 31).collect(),
            scalar: -42.5,
        }
    }

    fn file(&self) -> Vec<u8> {
        safetensors_bytes(
            &[
                Spec {
                    name: "w.bf16",
                    dtype: "BF16",
                    shape: &[3, 5],
                    bytes: le(&self.bf16, |v: bf16| v.to_le_bytes()),
                },
                Spec {
                    name: "w.f32",
                    dtype: "F32",
                    shape: &[7],
                    bytes: le(&self.f32, f32::to_le_bytes),
                },
                Spec {
                    name: "w.f64",
                    dtype: "F64",
                    shape: &[2, 2],
                    bytes: le(&self.f64, f64::to_le_bytes),
                },
                Spec {
                    name: "w.i64",
                    dtype: "I64",
                    shape: &[4],
                    bytes: le(&self.i64, i64::to_le_bytes),
                },
                Spec {
                    name: "w.u8",
                    dtype: "U8",
                    shape: &[9],
                    bytes: self.u8.clone(),
                },
                Spec {
                    name: "w.scalar",
                    dtype: "F32",
                    shape: &[],
                    bytes: self.scalar.to_le_bytes().to_vec(),
                },
                Spec {
                    name: "w.empty",
                    dtype: "I64",
                    shape: &[0],
                    bytes: vec![],
                },
            ],
            Some("pt"),
        )
    }
}

/// A file of F32 tensors of shape `[n]`, the i-th filled with `i`.
fn f32_tensors(names: &[&str], n: usize) -> Vec<u8> {
    let shape = [n];
    let specs: Vec<Spec> = names
        .iter()
        .enumerate()
        .map(|(i, &name)| Spec {
            name,
            dtype: "F32",
            shape: &shape,
            bytes: le(&vec![i as f32; n], f32::to_le_bytes),
        })
        .collect();
    safetensors_bytes(&specs, None)
}

#[test]
fn every_element_type_round_trips_through_eviction() {
    let mixed = Mixed::new();
    let path = write_file("round-trip", &mixed.file());
    let budget = 32; // the largest tensors: F64 [2, 2] and I64 [4]
    let mut m = Manager::new(Config::new(budget, Policy::EvictLru));
    let loaded = load_file(&mut m, &path, &evictable).unwrap();

    let names: Vec<&str> = loaded.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "w.bf16", "w.f32", "w.f64", "w.i64", "w.u8", "w.scalar", "w.empty"
        ]
    );
    let elements: Vec<Element> = loaded.iter().map(|t| t.element).collect();
    use Element::*;
    assert_eq!(elements, [BF16, F32, F64, I64, U8, F32, I64]);
    let without_id: Vec<&str> = loaded
        .iter()
        .filter(|t| t.id.is_none())
        .map(|t| t.name.as_str())
        .collect();
    assert_eq!(without_id, ["w.empty"]);
    assert_eq!(loaded[6].shape, [0]);
    for t in &loaded[..6] {
        assert_eq!(
            m.shape(t.id.unwrap()).unwrap(),
            t.shape.as_slice(),
            "{}",
            t.name
        );
    }
    assert_eq!(m.snapshot().entries.len(), 6);
    assert_eq!(m.stats().resident_bytes, 0, "nothing is put on the device");

    let id = |i: usize| loaded[i].id.unwrap();
    m.ensure_resident(&[id(0)]).unwrap();
    assert_eq!(read_back::<bf16>(&m, id(0)), mixed.bf16);
    m.ensure_resident(&[id(1)]).unwrap();
    assert_eq!(read_back::<f32>(&m, id(1)), mixed.f32);
    m.ensure_resident(&[id(2)]).unwrap();
    assert_eq!(read_back::<f64>(&m, id(2)), mixed.f64);
    m.ensure_resident(&[id(3)]).unwrap();
    assert_eq!(read_back::<i64>(&m, id(3)), mixed.i64);
    m.ensure_resident(&[id(4)]).unwrap();
    assert_eq!(read_back::<u8>(&m, id(4)), mixed.u8);
    m.ensure_resident(&[id(5)]).unwrap();
    assert_eq!(read_back::<f32>(&m, id(5)), [mixed.scalar]);
    // And the first again, after it was evicted.
    m.ensure_resident(&[id(0)]).unwrap();
    assert_eq!(read_back::<bf16>(&m, id(0)), mixed.bf16);

    let s = m.stats();
    assert!(s.evictions > 0);
    assert!(s.peak_resident_bytes <= budget, "{}", s.peak_resident_bytes);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn ids_follow_file_order() {
    // The helper lists the tensors in the header in reverse order.
    let path = write_file("file-order", &f32_tensors(&["c", "a", "b"], 4));
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let loaded = load_file(&mut m, &path, &evictable).unwrap();
    let names: Vec<&str> = loaded.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["c", "a", "b"]);
    let ids: Vec<TensorId> = loaded.iter().map(|t| t.id.unwrap()).collect();
    assert!(ids.windows(2).all(|w| w[0] < w[1]), "{ids:?}");
    std::fs::remove_file(path).unwrap();
}

#[test]
fn the_hint_callback_sets_each_hint() {
    let path = write_file(
        "hints",
        &f32_tensors(&["keep.a", "drop.b", "keep.c", "drop.d"], 4),
    );
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let by_name = |name: &str| {
        if name.starts_with("keep.") {
            Hint::Hot
        } else {
            Hint::Evictable
        }
    };
    let loaded = load_file(&mut m, &path, &by_name).unwrap();
    let hints: HashMap<TensorId, Hint> = m
        .snapshot()
        .entries
        .iter()
        .map(|e| (e.id, e.hint))
        .collect();
    for t in &loaded {
        assert_eq!(hints[&t.id.unwrap()], by_name(&t.name), "{}", t.name);
    }
    std::fs::remove_file(path).unwrap();
}

#[test]
fn an_unsupported_element_type_registers_nothing() {
    let file = safetensors_bytes(
        &[
            Spec {
                name: "fine",
                dtype: "F32",
                shape: &[2],
                bytes: vec![0; 8],
            },
            Spec {
                name: "half",
                dtype: "F16",
                shape: &[2],
                bytes: vec![0; 4],
            },
        ],
        None,
    );
    let path = write_file("unsupported", &file);
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let err = load_file(&mut m, &path, &evictable).unwrap_err();
    assert!(
        matches!(&err, LoadError::Unsupported { name, .. } if name == "half"),
        "{err}"
    );
    assert!(m.snapshot().entries.is_empty());
    assert_eq!(m.stats().host_bytes, 0);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_failure_part_way_through_unregisters_what_this_call_registered() {
    const N: usize = 1024;
    let bytes = N * size_of::<f32>();
    let mut m = Manager::new(Config {
        host_limit_bytes: 2 * bytes,
        ..Config::new(1 << 20, Policy::EvictLru)
    });
    let before = api::copy_host_vec_to_device(&Arc::new(vec![9.0f32; N]))
        .sync()
        .unwrap();
    let before = m.register(before, Hint::Evictable).unwrap();
    assert_eq!(
        m.stats().host_bytes,
        0,
        "a resident tensor holds no host bytes"
    );

    let path = write_file("rollback", &f32_tensors(&["one", "two", "three"], N));
    match load_file(&mut m, &path, &evictable) {
        Err(LoadError::Tier {
            name,
            source: TierError::HostBudgetExceeded { .. },
        }) => assert_eq!(name, "three"),
        other => panic!("expected a HostBudgetExceeded for three, got {other:?}"),
    }
    let entries = m.snapshot().entries;
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].id, before);
    assert_eq!(m.stats().host_bytes, 0);
    assert_eq!(m.stats().pinned_bytes, 0, "the blocks were unlocked again");
    assert!(read_back::<f32>(&m, before).iter().all(|&v| v == 9.0));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn a_missing_file_is_an_io_error() {
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let path = std::env::temp_dir().join("weights-no-such-file.safetensors");
    let err = load_file(&mut m, &path, &evictable).unwrap_err();
    assert!(matches!(err, LoadError::Io(_)), "{err}");
}

#[test]
fn f32_tensors_can_be_loaded_rounded_to_bf16() {
    // Two ties (to even: down, then up), a subnormal, and what has no
    // finite or ordered value.
    let values = [
        1.0f32,
        -2.5,
        f32::from_bits(0x3F80_8000),
        f32::from_bits(0x3F81_8000),
        f32::from_bits(0x0000_8001),
        f32::NAN,
        f32::INFINITY,
        f32::MAX,
    ];
    let spec = |name, shape, values: &[f32]| Spec {
        name,
        dtype: "F32",
        shape,
        bytes: le(values, f32::to_le_bytes),
    };
    let file = safetensors_bytes(
        &[
            spec("a.round", &[2, 4], &values),
            spec("a.kept", &[8], &values),
            spec("empty.round", &[0], &[]),
        ],
        None,
    );
    let path = write_file("rounded", &file);
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let element = |name: &str, stored: Element| {
        if name.ends_with(".round") {
            Element::BF16
        } else {
            stored
        }
    };
    let loaded = load_file_as(&mut m, &path, &evictable, &element).unwrap();

    use Element::*;
    let elements: Vec<Element> = loaded.iter().map(|t| t.element).collect();
    assert_eq!(elements, [BF16, F32, BF16]);
    assert_eq!(loaded[0].shape, [2, 4]);
    assert!(loaded[2].id.is_none());
    assert_eq!(m.stats().host_bytes, 8 * 2 + 8 * 4);

    let ids = [loaded[0].id.unwrap(), loaded[1].id.unwrap()];
    m.ensure_resident(&ids).unwrap();
    let rounded = read_back::<bf16>(&m, ids[0]);
    assert!(rounded[5].is_nan());
    let bits: Vec<u16> = rounded.iter().map(|v| v.to_bits()).collect();
    assert_eq!(bits[..5], [0x3F80, 0xC020, 0x3F80, 0x3F82, 0x0001]);
    assert_eq!(bits[6..], [0x7F80, 0x7F80]);
    let kept: Vec<u32> = read_back::<f32>(&m, ids[1])
        .iter()
        .map(|v| v.to_bits())
        .collect();
    assert_eq!(kept, values.map(f32::to_bits));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn any_other_conversion_registers_nothing() {
    use Element::*;
    for (dtype, size, from, to) in [
        ("F32", 4, F32, F64),
        ("F32", 4, F32, U8),
        ("BF16", 2, BF16, F32),
        ("F64", 8, F64, BF16),
        ("I64", 8, I64, BF16),
    ] {
        // The refused tensor comes second: the first must not be registered.
        let file = safetensors_bytes(
            &[
                Spec {
                    name: "first",
                    dtype: "F32",
                    shape: &[2],
                    bytes: vec![0; 8],
                },
                Spec {
                    name: "second",
                    dtype,
                    shape: &[2],
                    bytes: vec![0; 2 * size],
                },
            ],
            None,
        );
        let path = write_file("conversion", &file);
        let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
        let element = |name: &str, stored: Element| if name == "second" { to } else { stored };
        let err = load_file_as(&mut m, &path, &evictable, &element).unwrap_err();
        assert!(
            matches!(&err, LoadError::Conversion { name, from: f, to: t }
                if name == "second" && *f == from && *t == to),
            "{from:?} to {to:?}: {err}"
        );
        assert!(m.snapshot().entries.is_empty());
        // Nothing was even page-locked and then given back.
        assert_eq!(m.stats().pin_time, std::time::Duration::ZERO);
        std::fs::remove_file(path).unwrap();
    }
}

// `arc::load` on small files with ARC's names.

/// A directory laid out like ARC's release, holding `model`, `upper` and
/// `pointer` as its three files.
fn arc_dir(test: &str, model: &[u8], upper: &[u8], pointer: &[u8]) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("weights-arc-{test}-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("question_head/qh4in-full-e3")).unwrap();
    std::fs::write(dir.join(weights::arc::MODEL), model).unwrap();
    std::fs::write(dir.join(weights::arc::UPPER), upper).unwrap();
    std::fs::write(dir.join(weights::arc::POINTER), pointer).unwrap();
    dir
}

#[test]
fn arc_layers_are_found_by_their_full_prefix() {
    let model = f32_tensors(
        &[
            "model.language_model.layers.1.a",
            "model.language_model.layers.10.a",
            "model.language_model.layers.11.a",
            "model.language_model.layers.11.b",
            weights::arc::EMBEDDING,
        ],
        4,
    );
    let upper = f32_tensors(&["layers.12.a", "layers.12.b", "layers.13.a"], 4);
    let pointer = f32_tensors(&["q.weight"], 4);
    let dir = arc_dir("layers", &model, &upper, &pointer);
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let arc = weights::arc::load(&mut m, &dir).unwrap();
    assert_eq!(arc.layer(1).len(), 1, "layer 1 must not match 10 and 11");
    assert_eq!(arc.layer(11).len(), 2);
    assert_eq!(arc.layer(12).len(), 2);
    assert_eq!(arc.layer(13).len(), 1);
    assert_eq!(arc.embedding(), arc.model[4].id);
    let hints: HashMap<TensorId, Hint> = m
        .snapshot()
        .entries
        .iter()
        .map(|e| (e.id, e.hint))
        .collect();
    assert_eq!(hints[&arc.layer(1)[0]], Hint::Hot);
    assert_eq!(hints[&arc.embedding().expect("table")], Hint::Evictable);
    assert_eq!(hints[&arc.layer(12)[0]], Hint::Evictable);
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn arc_load_rounds_the_upper_layers_but_not_their_rates_and_mixer_norms() {
    // 1.1 is not a BF16 value: a rounded tensor shows it.
    let file = |names: &[&str]| {
        let specs: Vec<Spec> = names
            .iter()
            .map(|&name| Spec {
                name,
                dtype: "F32",
                shape: &[2],
                bytes: le(&[1.1f32; 2], f32::to_le_bytes),
            })
            .collect();
        safetensors_bytes(&specs, None)
    };
    let kept = [
        "layers.12.linear_attn.A_log",
        "layers.12.linear_attn.norm.weight",
    ];
    let rounded = [
        "layers.12.input_layernorm.weight",
        "layers.12.linear_attn.out_proj.weight",
        "layers.15.self_attn.q_norm.weight",
    ];
    let model = file(&[
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        weights::arc::EMBEDDING,
    ]);
    let upper = file(&[kept.as_slice(), &rounded].concat());
    let pointer = file(&["q.weight"]);
    let dir = arc_dir("rounding", &model, &upper, &pointer);
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let arc = weights::arc::load(&mut m, &dir).unwrap();

    for t in arc.model.iter().chain(&arc.pointer) {
        assert_eq!(t.element, Element::F32, "{}", t.name);
    }
    for name in kept {
        let t = arc.find(weights::arc::UPPER, name).unwrap();
        assert_eq!(t.element, Element::F32, "{name}");
        m.ensure_resident(&[t.id.unwrap()]).unwrap();
        assert_eq!(read_back::<f32>(&m, t.id.unwrap()), [1.1, 1.1], "{name}");
    }
    for name in rounded {
        let t = arc.find(weights::arc::UPPER, name).unwrap();
        assert_eq!(t.element, Element::BF16, "{name}");
        m.ensure_resident(&[t.id.unwrap()]).unwrap();
        let got = read_back::<bf16>(&m, t.id.unwrap());
        assert_eq!(got, [bf16::from_bits(0x3F8D); 2], "{name}");
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn arc_load_unregisters_earlier_files_when_a_later_one_fails() {
    let model = f32_tensors(
        &[
            "model.language_model.layers.0.a",
            "model.language_model.norm.weight",
        ],
        4,
    );
    let upper = f32_tensors(&["layers.12.a"], 4);
    let pointer = safetensors_bytes(
        &[Spec {
            name: "log_scale",
            dtype: "F16",
            shape: &[],
            bytes: vec![0; 2],
        }],
        None,
    );
    let dir = arc_dir("rollback", &model, &upper, &pointer);
    let mut m = Manager::new(Config::new(1 << 20, Policy::EvictLru));
    let err = weights::arc::load(&mut m, &dir).unwrap_err();
    assert!(matches!(err, LoadError::Unsupported { .. }), "{err}");
    assert!(m.snapshot().entries.is_empty());
    assert_eq!(m.stats().host_bytes, 0);
    assert_eq!(m.stats().pinned_bytes, 0, "the blocks were unlocked again");
    std::fs::remove_dir_all(dir).unwrap();
}
