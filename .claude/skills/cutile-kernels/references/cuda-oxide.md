# cuda-oxide: the SIMT alternative (not used by Rustile)

Same repository: https://github.com/NVIDIA/cuda-rust/tree/main/cuda-oxide.
Read from its README on 2026-12-20; nothing here has been built or run on this
machine.

You write code per thread and manage the grid yourself: thread and block
indices, shared memory, barriers, warp and cluster operations, TMA. It compiles
ahead of time from Rust to PTX. cuTile is the tile model: no thread indexing or
shared memory, JIT-compiled.

Worth raising with the user only when a kernel needs control that cuTile cannot
express (explicit shared memory, warp operations, irregular per-thread work), and
the need has been measured. It is a second toolchain: pinned Rust 1.99.1 with
`rustc-dev` and `llvm-tools`, CUDA 13.x, clang and LLVM. Adding it is the user's
decision, not part of a kernel task.
