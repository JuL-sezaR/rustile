//! `read_header` on files built by hand. CPU only.

mod common;

use std::io::Cursor;

use common::{Spec, data_start, file_bytes, header_json, safetensors_bytes};
use weights::{Element, HeaderTensor, LoadError, MAX_HEADER_BYTES, read_header};

fn read(file: &[u8]) -> Result<Vec<HeaderTensor>, LoadError> {
    read_header(&mut Cursor::new(file), file.len() as u64)
}

fn header_error(result: Result<Vec<HeaderTensor>, LoadError>) -> String {
    match result {
        Err(LoadError::Header(why)) => why,
        other => panic!("expected LoadError::Header, got {other:?}"),
    }
}

#[test]
fn reads_tensors_in_file_order() {
    let tensors = [
        Spec {
            name: "a",
            dtype: "F32",
            shape: &[2, 3],
            bytes: vec![1; 24],
        },
        Spec {
            name: "b",
            dtype: "BF16",
            shape: &[4],
            bytes: vec![2; 8],
        },
        Spec {
            name: "c",
            dtype: "U8",
            shape: &[5],
            bytes: vec![3; 5],
        },
    ];
    let file = safetensors_bytes(&tensors, Some("pt"));
    let data = data_start(&file);
    let got = read(&file).unwrap();
    let want = [
        ("a", Element::F32, vec![2, 3], 0, 24),
        ("b", Element::BF16, vec![4], 24, 8),
        ("c", Element::U8, vec![5], 32, 5),
    ]
    .map(|(name, element, shape, offset, bytes)| HeaderTensor {
        name: name.into(),
        element,
        shape,
        start: data + offset,
        bytes,
    });
    assert_eq!(got, want);
}

#[test]
fn accepts_rank_zero_and_empty_tensors() {
    let tensors = [
        Spec {
            name: "scalar",
            dtype: "F32",
            shape: &[],
            bytes: vec![0; 4],
        },
        Spec {
            name: "empty",
            dtype: "I64",
            shape: &[0],
            bytes: vec![],
        },
    ];
    let file = safetensors_bytes(&tensors, None);
    let got = read(&file).unwrap();
    assert_eq!(got.len(), 2);
    assert_eq!((got[0].shape.as_slice(), got[0].bytes), (&[][..], 4));
    assert_eq!(got[1].element, Element::I64);
    assert_eq!((got[1].shape.as_slice(), got[1].bytes), (&[0][..], 0));
}

#[test]
fn refuses_an_unsupported_element_type() {
    let tensors = [Spec {
        name: "half",
        dtype: "F16",
        shape: &[2],
        bytes: vec![0; 4],
    }];
    match read(&safetensors_bytes(&tensors, None)) {
        Err(LoadError::Unsupported { name, dtype }) => {
            assert_eq!((name.as_str(), dtype.as_str()), ("half", "F16"));
        }
        other => panic!("expected Unsupported, got {other:?}"),
    }
}

#[test]
fn refuses_a_file_shorter_than_the_length_field() {
    header_error(read(&[1, 2, 3]));
}

#[test]
fn refuses_a_header_longer_than_the_limit() {
    let file = (MAX_HEADER_BYTES + 1).to_le_bytes();
    match read(&file) {
        Err(LoadError::HeaderTooLarge { bytes }) => assert_eq!(bytes, MAX_HEADER_BYTES + 1),
        other => panic!("expected HeaderTooLarge, got {other:?}"),
    }
}

#[test]
fn refuses_a_header_cut_short() {
    let mut file = 100u64.to_le_bytes().to_vec();
    file.extend_from_slice(&[b' '; 10]);
    header_error(read(&file));
}

#[test]
fn refuses_a_header_that_is_not_json() {
    header_error(read(&file_bytes("not json", &[])));
}

#[test]
fn refuses_a_gap_between_tensors() {
    let tensors = [
        Spec {
            name: "a",
            dtype: "U8",
            shape: &[4],
            bytes: vec![],
        },
        Spec {
            name: "b",
            dtype: "U8",
            shape: &[4],
            bytes: vec![],
        },
    ];
    // b starts 2 bytes after a ends.
    let header = header_json(&tensors, &[(0, 4), (6, 10)], None);
    header_error(read(&file_bytes(&header, &[0; 10])));
}

#[test]
fn refuses_a_shape_that_does_not_match_its_bytes() {
    let tensors = [Spec {
        name: "a",
        dtype: "F32",
        shape: &[3],
        bytes: vec![],
    }];
    // Three F32 elements are 12 bytes, not 8.
    let header = header_json(&tensors, &[(0, 8)], None);
    header_error(read(&file_bytes(&header, &[0; 8])));
}

#[test]
fn refuses_a_file_longer_than_its_header_describes() {
    let tensors = [Spec {
        name: "a",
        dtype: "U8",
        shape: &[3],
        bytes: vec![7; 3],
    }];
    let mut file = safetensors_bytes(&tensors, None);
    let expected = file.len() as u64;
    file.push(0);
    match read(&file) {
        Err(LoadError::FileSize {
            expected: e,
            actual,
        }) => assert_eq!((e, actual), (expected, expected + 1)),
        other => panic!("expected FileSize, got {other:?}"),
    }
}

#[test]
fn error_messages() {
    let e = LoadError::FileSize {
        expected: 100,
        actual: 101,
    };
    assert_eq!(e.to_string(), "file is 101 bytes; its header describes 100");
    let e = LoadError::Unsupported {
        name: "half".into(),
        dtype: "F16".into(),
    };
    assert_eq!(
        e.to_string(),
        "tensor half has element type F16, which is not supported"
    );
}
