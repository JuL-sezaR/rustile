//! What can go wrong when loading a safetensors file.

use std::fmt;

use crate::MAX_HEADER_BYTES;

#[derive(Debug)]
pub enum LoadError {
    /// Opening, seeking or reading the file failed.
    Io(std::io::Error),
    /// The header is cut short, is not valid JSON, or describes tensors whose
    /// offsets or sizes do not add up.
    Header(String),
    /// The header claims to be longer than [`MAX_HEADER_BYTES`]. Nothing was
    /// allocated for it.
    HeaderTooLarge { bytes: u64 },
    /// The file's length is not what its header describes.
    FileSize { expected: u64, actual: u64 },
    /// A tensor has an element type the loader does not handle. Found before
    /// anything is registered.
    Unsupported { name: String, dtype: String },
    /// The manager refused a tensor. The tensors registered by the same call
    /// were unregistered again.
    Tier {
        name: String,
        source: tiermem::TierError,
    },
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::Io(e) => write!(f, "i/o error: {e}"),
            LoadError::Header(why) => write!(f, "bad header: {why}"),
            LoadError::HeaderTooLarge { bytes } => write!(
                f,
                "header of {bytes} bytes is longer than the {MAX_HEADER_BYTES} accepted"
            ),
            LoadError::FileSize { expected, actual } => {
                write!(f, "file is {actual} bytes; its header describes {expected}")
            }
            LoadError::Unsupported { name, dtype } => write!(
                f,
                "tensor {name} has element type {dtype}, which is not supported"
            ),
            LoadError::Tier { name, source } => write!(f, "registering tensor {name}: {source}"),
        }
    }
}

impl std::error::Error for LoadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LoadError::Io(e) => Some(e),
            LoadError::Tier { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl From<std::io::Error> for LoadError {
    fn from(e: std::io::Error) -> Self {
        LoadError::Io(e)
    }
}
