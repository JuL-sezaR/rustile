//! Prints a 64-bit hash of the output bits of ARC's passes on fixed token
//! ids, so that two builds can be compared: the same lines mean the same bits.
//!
//!   ARC_DIR=$HOME/models/arc-1.0-20261111 \
//!   cargo run --release -p arcmodel --example outputbits
//!
//! The trunk at 1 to 512 tokens with both embeddings, the signal heads on its
//! output's last row, and the question path at 64 and 512 tokens. Needs a GPU
//! and the three weight files of release `20261111` in `ARC_DIR`.
//!
//! It uses only the public API that commit `41325ca` has, so the same file
//! builds there.

use std::error::Error;
use std::path::PathBuf;

use arcmodel::{Embedding, Question, QuestionKind, question_with, signals, trunk_with};
use cutile::prelude::{DeviceOp, Tensor, ToHostVecOp};
use tiermem::{Config, Manager, Policy};
use weights::arc;

/// The 23 token ids of `arcmodel/tests/common/mod.rs`, repeated up to the
/// length asked for.
const IDS: [i32; 23] = [
    760, 6511, 314, 9338, 369, 11, 248044, 1024, 77, 130000, 42, 9, 200001, 5, 3333, 18, 99999, 2,
    248319, 0, 4096, 65535, 12345,
];

/// Room for every tensor of the three files.
const BUDGET: usize = 4 << 30;

/// FNV-1a, 64 bits.
#[derive(Clone, Copy)]
struct Hash(u64);

impl Hash {
    fn new() -> Self {
        Hash(0xcbf2_9ce4_8422_2325)
    }

    fn add(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }

    fn f64s(&mut self, values: &[f64]) {
        for v in values {
            self.add(&v.to_bits().to_le_bytes());
        }
    }

    fn tensor(&mut self, t: &Tensor<f32>) -> Result<(), Box<dyn Error>> {
        for &d in t.shape() {
            self.add(&d.to_le_bytes());
        }
        for v in t.dup().to_host_vec().sync()? {
            self.add(&v.to_bits().to_le_bytes());
        }
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let dir = std::env::var_os("ARC_DIR")
        .map(PathBuf::from)
        .ok_or("set ARC_DIR to the directory holding ARC 1.0's files")?;
    let mut mgr = Manager::new(Config::new(BUDGET, Policy::EvictLookahead));
    let arc = arc::load(&mut mgr, &dir)?;
    let ids = |tokens: usize| -> Vec<i32> { IDS.iter().copied().cycle().take(tokens).collect() };
    let mut all = Hash::new();
    let mut print = |label: String, h: Hash| {
        println!("{label}: {:016x}", h.0);
        all.add(&h.0.to_le_bytes());
    };

    for tokens in [1, 23, 64, 65, 321, 512] {
        for from in [Embedding::HostRows, Embedding::Device] {
            let out = trunk_with(&mut mgr, &arc, &ids(tokens), from)?;
            let mut h = Hash::new();
            h.tensor(&out)?;
            print(format!("trunk {tokens} {from:?}"), h);

            let s = signals(&mut mgr, &arc, &out, tokens - 1)?;
            let mut h = Hash::new();
            h.f64s(&s.pii_payload);
            h.f64s(&s.topic_domain);
            h.f64s(&s.topic_operation);
            print(format!("signals {tokens} {from:?}"), h);
        }
    }

    for (tokens, kind, options) in [
        (64, QuestionKind::Choice, vec![5, 20, 62]),
        (512, QuestionKind::Score, vec![63, 64, 300, 510]),
    ] {
        for from in [Embedding::HostRows, Embedding::Device] {
            let q = Question {
                ids: &ids(tokens),
                options: &options,
                kind,
            };
            let a = question_with(&mut mgr, &arc, &q, from)?;
            let mut h = Hash::new();
            h.f64s(&a.logits);
            h.f64s(&a.probabilities);
            print(format!("question {tokens} {from:?}"), h);
        }
    }

    println!("all: {:016x}", all.0);
    Ok(())
}
