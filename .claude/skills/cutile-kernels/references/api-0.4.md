# cutile 0.4.0: limits and version differences

Pinned source: `~/.cargo/registry/src/*/cutile-0.4.0/` (also `cutile-compiler`,
`cuda-core`, `cuda-async`, all 0.4.0). Project home:
https://github.com/NVIDIA/cuda-rust/tree/main/cutile-rs (`NVlabs/cutile-rs` is
archived). The project calls itself early-stage.

## Observed limits (from docs/design/kernels.md, probed on the RTX 5080, CUDA 13.3)

- No I64 to I32 conversion inside a kernel: `convert_tile::<i32, i64>` fails, and
  `trunci(x, overflow::None)` fails to compile. `gather` takes `i32` ids only.
- A scalar broadcast to `shape![CONST_GENERIC]` does not type-check in a generic
  kernel; broadcast to `y.shape()` instead.
- `mma` takes BF16, F32 or F64 operands.
- Writing BF16 output from a computing kernel has not been probed.
- First-call JIT time grows with tile elements: about 0.3 s up to 4096, 0.9 s at
  32,768, 20 s at 262,144.

## Compile options

`cutile::tile_kernel::CompileOptions`: `occupancy(i32)`,
`max_divisibility(i32)`, `device_debug(bool)`, `sanitize_memcheck(bool)`.
Passed with `.compile_options(..)` on the launch.

## Not in 0.4.0 (0.5.0 or later; 0.5.1 is on crates.io as of 2026-12-20)

- Tile libraries (`#[cutile::foreign]`), which also need CUDA 13.5.
- `CompileOptions::codegen` and `debug_info(..)`, which replace `device_debug`.
- Unsafe unicast/multicast operations, and `condition.likely::<..>()`.

0.5.0 is also a breaking release (`cuda_core` and `cuda_async` APIs,
`DeviceCopy` bounds), so its examples do not compile here. Changelog:
https://github.com/NVIDIA/cuda-rust/blob/main/cutile-rs/CHANGELOG.md
