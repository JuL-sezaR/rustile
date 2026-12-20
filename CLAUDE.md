# Rustile

## Kernel work: load the project skill first

Before debugging, testing, optimizing or writing a GPU kernel (`tilekernels`, or
anything that launches one), invoke the matching skill with the Skill tool,
before reading code and in addition to any general debugging or planning skill:

| Task | Skill |
|---|---|
| Write or change a kernel | `cutile-kernels` |
| Wrong output, NaN, crash, tests, tolerances | `kernel-verification` |
| Slow kernel, tile sizes, profiling | `kernel-performance` |

They hold facts about this repo and machine that a general method does not have.
