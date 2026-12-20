# Project skills

| Skill | Use it for |
|---|---|
| `cutile-kernels` | writing and changing cuTile kernels, launches, compile limits, use with `tiermem`; bundles the memory guard |
| `kernel-verification` | CPU reference tests, tolerances, wrong output, Compute Sanitizer |
| `kernel-performance` | what bounds a kernel, tile shapes, profiling, benchmark commands |

## Versions checked

2026-12-20: cutile 0.4.0 (pinned), CUDA 13.3, RTX 5080 Laptop, WSL2. Claims
about newer cuTile and about `cuda-oxide` come from
https://github.com/NVIDIA/cuda-rust as read on that date.

Update the skills when the `cutile` pin changes; `device_debug` and several
limits will.

## Known gaps

- Sanitizer: only `memcheck` on a raw-pointer fault was tried.
- `ncu` is blocked on this machine; no hardware-counter advice is verified.
- `cuda-oxide` has not been built here.
- No streams, graphs or multi-GPU guidance: Rustile has no kernel that needs it.
- Triggering depends on the repo's `CLAUDE.md`. Without it, "output looks off"
  and "too slow" loaded only a generic debugging skill. With it, both loaded
  the right skill (2026-12-20, one run each). A public release needs the same
  lines in the user's project instructions.
- Tested with one run per prompt, with the agent told where the skills were.
