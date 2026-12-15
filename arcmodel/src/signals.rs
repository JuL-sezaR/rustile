//! ARC's three signal heads on the trunk's output.
//!
//! Each head reads the trunk's output (after the final norm) at one token,
//! normally the last, and gives one probability per class:
//!
//! ```text
//! x = (h - mean) / scale
//! z = net.2(relu(net.0(x)))              net.0: 1024 -> 256, net.2: 256 -> classes
//! p = sigmoid(platt[:, 0] * z + platt[:, 1])
//! ```
//!
//! **The activation between the two layers is inferred, not published.**
//! Rayline's release has the tensors but not the function. ReLU is the one of
//! 11 candidates that comes closest to the 26 published results (largest
//! difference 0.0254, mean 0.0012; the next, Leaky ReLU with a slope of 0.01,
//! gives 0.0319 and 0.0015). The table is in `docs/design/arc-forward.md`,
//! "The signal heads' activation", and `tools/signal_activation.py` makes it.
//!
//! The matrix work runs on the device in F32 through the tile kernels; the
//! Platt step is on the host in F64, as the heads' `platt` tensors are F64.
//! Rendering a request into token ids is not part of rustile.

use std::sync::Arc;

use cutile::api;
use cutile::prelude::{DeviceOp, Reshape, Tensor, ToHostVecOp};
use tiermem::{Manager, TensorId};
use tilekernels::{gather, linear, relu, standardize};
use weights::Element;
use weights::arc::{ArcWeights, MODEL};

use crate::{HIDDEN, ModelError};

/// The classes of `pii.payload`, in the order of the head's output
/// (`provenance.json`, `components.signals.pii.payload.classes`).
pub const PII_PAYLOAD: [&str; 15] = [
    "person_name",
    "contact",
    "postal_address",
    "birth_date",
    "government_id",
    "financial_account",
    "payment_card",
    "credential",
    "health",
    "network_device_id",
    "record_id",
    "vehicle_id",
    "sensitive_attribute",
    "geolocation",
    "any",
];

/// The classes of `topic.domain`, in the order of the head's output.
pub const TOPIC_DOMAIN: [&str; 6] = [
    "software",
    "science_math_engineering",
    "business_finance",
    "legal_policy",
    "healthcare",
    "humanities_writing",
];

/// The classes of `topic.operation`, in the order of the head's output.
pub const TOPIC_OPERATION: [&str; 9] = [
    "extract",
    "transform",
    "summarize",
    "translate",
    "code_understand",
    "code_write",
    "debug_diagnose",
    "test_validate",
    "discuss_plan",
];

/// Units in each head's hidden layer.
const UNITS: usize = 256;

/// The probabilities of the three heads, each in the order of its class list
/// ([`PII_PAYLOAD`], [`TOPIC_DOMAIN`], [`TOPIC_OPERATION`]).
///
/// They come from an *inferred* activation (see the module's description).
#[derive(Debug, Clone, PartialEq)]
pub struct Signals {
    pub pii_payload: Vec<f64>,
    pub topic_domain: Vec<f64>,
    pub topic_operation: Vec<f64>,
}

/// The seven tensors of one head.
#[derive(Debug, Clone, Copy)]
struct HeadIds {
    mean: TensorId,
    scale: TensorId,
    w0: TensorId,
    b0: TensorId,
    w1: TensorId,
    b1: TensorId,
    platt: TensorId,
}

impl HeadIds {
    fn all(&self) -> [TensorId; 7] {
        [
            self.mean, self.scale, self.w0, self.b0, self.w1, self.b1, self.platt,
        ]
    }
}

/// The three heads' probabilities at row `row` of `normed`, the trunk's
/// output `[tokens, 1024]` (what [`crate::trunk`] returns). For a request's
/// signals this is its last token's row.
///
/// **The activation inside the heads is inferred (ReLU), not published**:
/// see the module's description. Makes each head's weights resident, one head
/// after another. Every tensor is found and checked, and the row is checked,
/// before anything is launched.
pub fn signals(
    mgr: &mut Manager,
    arc: &ArcWeights,
    normed: &Tensor<f32>,
    row: usize,
) -> Result<Signals, ModelError> {
    check_row(normed.shape(), row)?;
    let heads = [
        head_ids(arc, "pii.payload", PII_PAYLOAD.len())?,
        head_ids(arc, "topic.domain", TOPIC_DOMAIN.len())?,
        head_ids(arc, "topic.operation", TOPIC_OPERATION.len())?,
    ];
    let row_id = api::copy_host_vec_to_device(&Arc::new(vec![row as i32]))
        .sync()?
        .reshape(&[1])?;
    let h = gather(normed, &row_id)?;
    let [pii_payload, topic_domain, topic_operation] = heads.map(|ids| run_head(mgr, &h, &ids));
    Ok(Signals {
        pii_payload: pii_payload?,
        topic_domain: topic_domain?,
        topic_operation: topic_operation?,
    })
}

/// One head on `h`, `[1, 1024]`.
fn run_head(mgr: &mut Manager, h: &Tensor<f32>, ids: &HeadIds) -> Result<Vec<f64>, ModelError> {
    mgr.ensure_resident(&ids.all())?;
    let w = |id: TensorId| -> Result<&Tensor<f32>, ModelError> { Ok(mgr.tensor(id)?) };
    let x = standardize(h, w(ids.mean)?, w(ids.scale)?)?;
    let x = linear(&x, w(ids.w0)?, Some(w(ids.b0)?))?;
    let x = relu(&x)?;
    let z = linear(&x, w(ids.w1)?, Some(w(ids.b1)?))?;
    let z: Vec<f32> = z.dup().to_host_vec().sync()?;
    let platt: Vec<f64> = mgr.tensor::<f64>(ids.platt)?.dup().to_host_vec().sync()?;
    Ok(platt_map(&z, &platt))
}

/// `[tokens, HIDDEN]` with `row` among the tokens.
fn check_row(shape: &[i32], row: usize) -> Result<(), ModelError> {
    match shape {
        [tokens, width] if *tokens > 0 && *width as usize == HIDDEN => {
            if row >= *tokens as usize {
                return Err(ModelError::Input(format!(
                    "row {row} is not in a sequence of {tokens} tokens"
                )));
            }
            Ok(())
        }
        other => Err(ModelError::Input(format!(
            "the heads read a [tokens, {HIDDEN}] hidden state, not {other:?}"
        ))),
    }
}

/// `sigmoid(a * z + b)` for each class, with `platt` as the file stores it:
/// `[classes, 2]`, row `c` being `a, b` of class `c`. In F64 (the tensor's
/// type). A NaN in `z` stays a NaN.
fn platt_map(z: &[f32], platt: &[f64]) -> Vec<f64> {
    assert_eq!(platt.len(), 2 * z.len(), "one (a, b) pair per class");
    z.iter()
        .zip(platt.as_chunks::<2>().0)
        .map(|(&z, ab)| 1.0 / (1.0 + (-(ab[0] * f64::from(z) + ab[1])).exp()))
        .collect()
}

/// The ids of head `head`'s seven tensors, after checking each one's type and
/// shape for a head of `classes` classes. A tensor that is absent, or has no
/// id, is [`ModelError::Missing`]; one of another type or shape is
/// [`ModelError::Input`].
fn head_ids(arc: &ArcWeights, head: &str, classes: usize) -> Result<HeadIds, ModelError> {
    let wanted = [
        ("mean", Element::F32, vec![HIDDEN]),
        ("scale", Element::F32, vec![HIDDEN]),
        ("net.0.weight", Element::F32, vec![UNITS, HIDDEN]),
        ("net.0.bias", Element::F32, vec![UNITS]),
        ("net.2.weight", Element::F32, vec![classes, UNITS]),
        ("net.2.bias", Element::F32, vec![classes]),
        ("platt", Element::F64, vec![classes, 2]),
    ];
    let mut found = Vec::with_capacity(wanted.len());
    for (part, element, shape) in &wanted {
        let name = format!("signals.{head}.{part}");
        let t = arc
            .find(MODEL, &name)
            .ok_or_else(|| ModelError::Missing(name.clone()))?;
        if t.element != *element || t.shape != *shape {
            return Err(ModelError::Input(format!(
                "{name} is {:?} {:?}, the {head} head needs {element:?} {shape:?}",
                t.element, t.shape
            )));
        }
        found.push((name, t.id));
    }
    let id = |i: usize| {
        let (name, id) = &found[i];
        id.ok_or_else(|| ModelError::Missing(name.clone()))
    };
    Ok(HeadIds {
        mean: id(0)?,
        scale: id(1)?,
        w0: id(2)?,
        b0: id(3)?,
        w1: id(4)?,
        b1: id(5)?,
        platt: id(6)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use weights::LoadedTensor;

    fn loaded(name: &str, element: Element, shape: &[usize]) -> LoadedTensor {
        LoadedTensor {
            name: name.to_string(),
            element,
            shape: shape.to_vec(),
            id: None,
        }
    }

    /// The seven tensors of a head as the file lists them. There are no ids:
    /// registering tensors needs a manager, and these tests need no device.
    fn head_tensors(head: &str, classes: usize) -> Vec<LoadedTensor> {
        let n = |part: &str| format!("signals.{head}.{part}");
        vec![
            loaded(&n("mean"), Element::F32, &[HIDDEN]),
            loaded(&n("scale"), Element::F32, &[HIDDEN]),
            loaded(&n("net.0.weight"), Element::F32, &[UNITS, HIDDEN]),
            loaded(&n("net.0.bias"), Element::F32, &[UNITS]),
            loaded(&n("net.2.weight"), Element::F32, &[classes, UNITS]),
            loaded(&n("net.2.bias"), Element::F32, &[classes]),
            loaded(&n("platt"), Element::F64, &[classes, 2]),
        ]
    }

    fn weights(model: Vec<LoadedTensor>) -> ArcWeights {
        ArcWeights {
            model,
            upper: vec![],
            pointer: vec![],
        }
    }

    fn input_error(r: Result<impl std::fmt::Debug, ModelError>) -> String {
        match r {
            Err(ModelError::Input(why)) => why,
            other => panic!("not an input error: {other:?}"),
        }
    }

    #[test]
    fn the_heads_have_15_6_and_9_classes_with_distinct_names() {
        assert_eq!(
            (PII_PAYLOAD.len(), TOPIC_DOMAIN.len(), TOPIC_OPERATION.len()),
            (15, 6, 9)
        );
        for classes in [&PII_PAYLOAD[..], &TOPIC_DOMAIN[..], &TOPIC_OPERATION[..]] {
            let mut sorted = classes.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), classes.len(), "{classes:?}");
        }
    }

    #[test]
    fn a_row_inside_the_hidden_state_is_accepted() {
        let h = HIDDEN as i32;
        assert!(check_row(&[1, h], 0).is_ok());
        assert!(check_row(&[23, h], 22).is_ok());
        // The head reads one row, so the trunk's own limit on tokens is not
        // this function's business.
        assert!(check_row(&[1000, h], 999).is_ok());
    }

    #[test]
    fn a_row_past_the_end_a_wrong_width_and_the_wrong_rank_are_refused() {
        let h = HIDDEN as i32;
        let why = input_error(check_row(&[23, h], 23));
        assert!(why.contains("row 23") && why.contains("23 tokens"), "{why}");
        assert!(input_error(check_row(&[23, h - 1], 0)).contains("1024"));
        let shapes: [&[i32]; 4] = [&[], &[h], &[1, 1, h], &[0, h]];
        for shape in shapes {
            input_error(check_row(shape, 0));
        }
    }

    #[test]
    fn the_platt_map_is_a_sigmoid_of_a_times_z_plus_b() {
        let p = platt_map(&[0.0, 1.0], &[2.0, 0.5, 2.0, -2.0]);
        assert!((p[0] - 0.622_459_331_201_854_6).abs() < 1e-15, "{}", p[0]);
        assert_eq!(p[1], 0.5);
    }

    #[test]
    fn the_platt_map_saturates_and_keeps_nan() {
        let z = [-1000.0, 1000.0, f32::NAN];
        let p = platt_map(&z, &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
        assert_eq!(&p[..2], [0.0, 1.0]);
        assert!(p[2].is_nan(), "a NaN became {}", p[2]);
    }

    #[test]
    fn a_head_with_a_missing_tensor_names_it() {
        let mut model = head_tensors("pii.payload", PII_PAYLOAD.len());
        model.retain(|t| !t.name.ends_with(".platt"));
        match head_ids(&weights(model), "pii.payload", PII_PAYLOAD.len()) {
            Err(ModelError::Missing(name)) => assert_eq!(name, "signals.pii.payload.platt"),
            other => panic!("not Missing: {other:?}"),
        }
    }

    #[test]
    fn a_tensor_of_the_wrong_shape_or_type_is_refused_and_named() {
        let classes = PII_PAYLOAD.len();
        let mut wrong_shape = head_tensors("pii.payload", classes);
        wrong_shape[4] = loaded(
            "signals.pii.payload.net.2.weight",
            Element::F32,
            &[14, UNITS],
        );
        let why = input_error(head_ids(&weights(wrong_shape), "pii.payload", classes));
        assert!(
            why.contains("net.2.weight") && why.contains("[14, 256]"),
            "{why}"
        );

        let mut wrong_type = head_tensors("pii.payload", classes);
        wrong_type[6] = loaded("signals.pii.payload.platt", Element::F32, &[classes, 2]);
        let why = input_error(head_ids(&weights(wrong_type), "pii.payload", classes));
        assert!(why.contains("platt"), "{why}");
    }

    #[test]
    fn a_tensor_with_no_id_is_missing_not_a_panic() {
        // A tensor with no elements has no id (`LoadedTensor::id`).
        let classes = TOPIC_DOMAIN.len();
        let model = head_tensors("topic.domain", classes);
        match head_ids(&weights(model), "topic.domain", classes) {
            Err(ModelError::Missing(name)) => assert_eq!(name, "signals.topic.domain.mean"),
            other => panic!("not Missing: {other:?}"),
        }
    }
}
