//! Loads safetensors files into a [`tiermem::Manager`], one tensor at a time,
//! without putting them on the device.
//!
//! [`read_header`] reads and checks a file's header with the `safetensors`
//! crate's own validation (offsets contiguous from 0, shape times element size
//! equal to each byte span, checked arithmetic).

mod error;

use std::io::Read;

use cutile::half::bf16;
use safetensors::Dtype;
use safetensors::tensor::Metadata;

pub use error::LoadError;

/// The element types the loader supports: the five in ARC's files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    BF16,
    F32,
    F64,
    I64,
    U8,
}

impl Element {
    /// Bytes per element.
    pub fn size(self) -> usize {
        match self {
            Element::U8 => 1,
            Element::BF16 => 2,
            Element::F32 => 4,
            Element::F64 | Element::I64 => 8,
        }
    }
}

/// One tensor as the header describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeaderTensor {
    pub name: String,
    pub element: Element,
    pub shape: Vec<usize>,
    /// Offset of the first byte in the file (not in the data section).
    pub start: u64,
    /// Length in bytes; 0 for a tensor with no elements.
    pub bytes: usize,
}

/// Longest header accepted, the same limit the safetensors crate uses.
pub const MAX_HEADER_BYTES: u64 = 100_000_000;

/// Reads the header from the start of `reader` and checks it against
/// `file_len`, the file's length in bytes. Tensors come back in file order.
pub fn read_header(reader: &mut impl Read, file_len: u64) -> Result<Vec<HeaderTensor>, LoadError> {
    let mut len = [0u8; 8];
    read_or(reader, &mut len, "file is shorter than 8 bytes")?;
    let n = u64::from_le_bytes(len);
    if n > MAX_HEADER_BYTES {
        return Err(LoadError::HeaderTooLarge { bytes: n });
    }
    // At most MAX_HEADER_BYTES, so it fits in a usize on any 64-bit host.
    let mut header = vec![0u8; n as usize];
    read_or(reader, &mut header, "header is cut short")?;
    let metadata: Metadata =
        serde_json::from_slice(&header).map_err(|e| LoadError::Header(e.to_string()))?;
    let data_start = 8 + n;
    let expected = data_start + metadata.data_len() as u64;
    if expected != file_len {
        return Err(LoadError::FileSize {
            expected,
            actual: file_len,
        });
    }
    metadata
        .offset_keys()
        .into_iter()
        .map(|name| {
            let info = metadata
                .info(&name)
                .expect("offset_keys lists only names the metadata holds");
            let element = match info.dtype {
                Dtype::BF16 => Element::BF16,
                Dtype::F32 => Element::F32,
                Dtype::F64 => Element::F64,
                Dtype::I64 => Element::I64,
                Dtype::U8 => Element::U8,
                other => {
                    return Err(LoadError::Unsupported {
                        name,
                        dtype: format!("{other:?}"),
                    });
                }
            };
            let (start, end) = info.data_offsets;
            Ok(HeaderTensor {
                element,
                shape: info.shape.clone(),
                start: data_start + start as u64,
                bytes: end - start,
                name,
            })
        })
        .collect()
}

/// Fills `buf`, turning a file that ends too soon into [`LoadError::Header`].
fn read_or(reader: &mut impl Read, buf: &mut [u8], why: &str) -> Result<(), LoadError> {
    reader.read_exact(buf).map_err(|e| match e.kind() {
        std::io::ErrorKind::UnexpectedEof => LoadError::Header(why.into()),
        _ => LoadError::Io(e),
    })
}

/// An element type that can be built from its little-endian bytes.
#[allow(dead_code)] // used by `load_file` (step 13)
pub(crate) trait FromLeBytes: cutile::DType {
    const SIZE: usize;
    fn from_le(chunk: &[u8]) -> Self;
}

impl FromLeBytes for bf16 {
    const SIZE: usize = 2;
    fn from_le(chunk: &[u8]) -> Self {
        bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]]))
    }
}

impl FromLeBytes for f32 {
    const SIZE: usize = 4;
    fn from_le(chunk: &[u8]) -> Self {
        f32::from_le_bytes(chunk.try_into().expect("4 bytes"))
    }
}

impl FromLeBytes for f64 {
    const SIZE: usize = 8;
    fn from_le(chunk: &[u8]) -> Self {
        f64::from_le_bytes(chunk.try_into().expect("8 bytes"))
    }
}

impl FromLeBytes for i64 {
    const SIZE: usize = 8;
    fn from_le(chunk: &[u8]) -> Self {
        i64::from_le_bytes(chunk.try_into().expect("8 bytes"))
    }
}

impl FromLeBytes for u8 {
    const SIZE: usize = 1;
    fn from_le(chunk: &[u8]) -> Self {
        chunk[0]
    }
}

/// The values in `bytes`, read as little-endian `T`s.
///
/// Panics if `bytes.len()` is not a multiple of `T::SIZE`.
#[allow(dead_code)] // used by `load_file` (step 13)
pub(crate) fn convert<T: FromLeBytes>(bytes: &[u8]) -> Vec<T> {
    assert!(
        bytes.len().is_multiple_of(T::SIZE),
        "{} bytes is not a multiple of the element size {}",
        bytes.len(),
        T::SIZE
    );
    bytes.chunks_exact(T::SIZE).map(T::from_le).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn element_sizes() {
        assert_eq!(Element::BF16.size(), 2);
        assert_eq!(Element::F32.size(), 4);
        assert_eq!(Element::F64.size(), 8);
        assert_eq!(Element::I64.size(), 8);
        assert_eq!(Element::U8.size(), 1);
    }

    #[test]
    fn converts_bf16() {
        let got = convert::<bf16>(&[0x80, 0x3F, 0x00, 0xC0]);
        assert_eq!(got, [bf16::from_f32(1.0), bf16::from_f32(-2.0)]);
    }

    #[test]
    fn converts_f32() {
        let values = [0.0f32, -1.5, f32::MIN, f32::MAX, f32::MIN_POSITIVE];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(convert::<f32>(&bytes), values);
    }

    #[test]
    fn converts_f64() {
        let values = [0.0f64, -1.5, f64::MIN, f64::MAX, f64::MIN_POSITIVE];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(convert::<f64>(&bytes), values);
    }

    #[test]
    fn converts_i64() {
        let values = [0i64, -1, i64::MIN, i64::MAX, 1 << 40];
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(convert::<i64>(&bytes), values);
    }

    #[test]
    fn converts_u8() {
        assert_eq!(convert::<u8>(&[0, 255]), [0, 255]);
    }

    #[test]
    fn converts_nothing_to_nothing() {
        assert!(convert::<f32>(&[]).is_empty());
    }

    #[test]
    #[should_panic(expected = "not a multiple")]
    fn convert_refuses_a_partial_element() {
        convert::<f32>(&[0, 0, 0]);
    }
}
