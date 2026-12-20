# Compute Sanitizer with cuTile Rust

General use of the tools is in the installed skill
`compute-sanitizer-diagnose-cuda-bugs`. This file has what was tried here
(2026-12-20, WSL2, RTX 5080, CUDA 13.3, cutile 0.4.0).

Build first, then run the binary under the sanitizer:

```sh
G=.claude/skills/cutile-kernels/scripts/guard.sh
$G cargo test --release -p tilekernels --test softmax --no-run   # prints the binary path
$G /usr/local/cuda-13.3/bin/compute-sanitizer --tool memcheck <binary>
```

## What a planted fault showed

A kernel writing 128 `f32` through a raw pointer into a 16-element buffer:

- Run directly, the launch returned success.
- Under `memcheck` it reported `Invalid __global__ write`, with the kernel entry
  name and block, with or without `CompileOptions::sanitize_memcheck(true)`.
- Elements 32 to 127 were reported; **16 to 31 were not**. A small overrun past a
  small buffer can pass `memcheck`, so a clean run is not proof.

Only `memcheck` on a raw-pointer fault was tried. `racecheck`, `initcheck` and
faults through partition views have not been tried with cuTile.
