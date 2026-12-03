//! Builds safetensors files by hand, so the tests do not depend on the
//! `safetensors` crate's writer.

#![allow(dead_code)] // each test binary uses a different part

use std::path::PathBuf;

/// One tensor: name, dtype as written in the header ("BF16", "F16", ...),
/// shape, and its bytes.
pub struct Spec<'a> {
    pub name: &'a str,
    pub dtype: &'a str,
    pub shape: &'a [usize],
    pub bytes: Vec<u8>,
}

/// The header JSON for `tensors`, in reverse order, with `__metadata__` first
/// if given. `offsets` gives each tensor's `data_offsets`.
pub fn header_json(tensors: &[Spec], offsets: &[(usize, usize)], metadata: Option<&str>) -> String {
    let mut entries = Vec::new();
    if let Some(m) = metadata {
        entries.push(format!(r#""__metadata__":{{"format":"{m}"}}"#));
    }
    for (t, (s, e)) in tensors.iter().zip(offsets).rev() {
        let shape: Vec<String> = t.shape.iter().map(|d| d.to_string()).collect();
        entries.push(format!(
            r#""{}":{{"dtype":"{}","shape":[{}],"data_offsets":[{s},{e}]}}"#,
            t.name,
            t.dtype,
            shape.join(",")
        ));
    }
    format!("{{{}}}", entries.join(","))
}

/// The 8-byte length, the header padded with spaces to a multiple of 8 bytes,
/// then `data`.
pub fn file_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut header = header.as_bytes().to_vec();
    while !header.len().is_multiple_of(8) {
        header.push(b' ');
    }
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(&header);
    out.extend_from_slice(data);
    out
}

/// The file's bytes. Data is laid out in the order given; the header lists
/// the tensors in reverse order (to test that the reader sorts by offset),
/// with `__metadata__` first if given. The header is padded with spaces to a
/// multiple of 8 bytes.
pub fn safetensors_bytes(tensors: &[Spec], metadata: Option<&str>) -> Vec<u8> {
    let mut offsets = Vec::new();
    let mut data = Vec::new();
    for t in tensors {
        let start = data.len();
        data.extend_from_slice(&t.bytes);
        offsets.push((start, data.len()));
    }
    file_bytes(&header_json(tensors, &offsets, metadata), &data)
}

/// Size of the length field and the padded header at the start of `file`.
pub fn data_start(file: &[u8]) -> u64 {
    8 + u64::from_le_bytes(file[..8].try_into().unwrap())
}

/// Writes those bytes to a new file under the system temp directory, with a
/// name unique to the test (test name plus process id), and returns its path.
pub fn write_file(test: &str, bytes: &[u8]) -> PathBuf {
    let path =
        std::env::temp_dir().join(format!("weights-{test}-{}.safetensors", std::process::id()));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// Little-endian bytes of each value.
pub fn le<const N: usize, T: Copy>(values: &[T], to: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    values.iter().flat_map(|&v| to(v)).collect()
}
