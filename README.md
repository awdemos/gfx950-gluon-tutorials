# Gluon Kernel Tutorials for AMD GFX9 GPUs

A tutorial repository of GPU kernels written in Gluon, a block-level programming model built on Triton, for AMD gfx950-class hardware. It builds a matrix multiply step by step, with each version adding one optimization, and includes a Flash Attention kernel plus supporting notes on memory, LDS, and matrix-unit throughput.

## Why Gluon instead of Triton

Triton lets you describe what to compute and leaves scheduling, register allocation, and data layout to the compiler. That is the right trade for portable code. Gluon gives the kernel author explicit control over layouts, pipeline structure, and register budget, which is what you need when you are chasing the last part of peak throughput on one specific architecture. [`docs/performance_philosophy.md`](docs/performance_philosophy.md) has the full argument.

## Requirements

The kernels target AMD gfx950 hardware and a Triton build that provides the Gluon dialect. Setup steps, dependency versions, and how to run the benchmarks are documented in [`CONTRIBUTING.md`](CONTRIBUTING.md) and in the README for each kernel directory; check those before running anything here.

## Start here

Open [`kernels/gemm/README.md`](kernels/gemm/README.md) and follow the version series for the FP16 GEMM (`a16w16`). Each version isolates one change: a layout, a pipeline stage, or a scheduling decision. Read the version notes alongside the code, then run the benchmark described there.

From there, the 8-bit (`a8w8`) and MXFP4 (`a4w4`) kernels show how the same design transfers to 8-bit and 4-bit compute with microscaling. [`kernels/attention/`](kernels/attention/README.md) applies the same reasoning to Flash Attention, where the softmax vector math has to share the SIMD unit with the matrix instructions.

The `aXwY` names mean X bits for the activation and Y bits for the weight.

## Repository layout

```
.
├── kernels/              # The tutorial: step-by-step kernel implementations
│   ├── gemm/             # GEMM series (a16w16, a8w8, a4w4)
│   └── attention/        # Flash Attention forward (fmha_v3, fmha_v4)
├── docs/                 # Performance philosophy, LDS throughput, memory bandwidth,
│                         # MFMA efficiency, warp pipelining, IR dump regeneration
├── layout_plot/          # LaTeX-based layout visualization (blocked, dot, LDS)
├── scripts/              # Benchmarks, rocprof and ATT automation, counter collection
├── experiments/          # Standalone validations referenced from kernel READMEs
├── plugins/
├── ROADMAP.md            # Done, in progress, planned
└── CHANGELOG.md          # Changes driven by upstream Triton / compiler evolution
```

### Where to go for what

| If you want to… | Look in |
|---|---|
| Walk the full optimization workflow end to end | [`kernels/gemm/`](kernels/gemm/README.md) |
| Apply the same design to 8-bit and MXFP4 | [`kernels/gemm/`](kernels/gemm/README.md) |
| Work on Flash Attention, where vector math competes with the matrix unit | [`kernels/attention/`](kernels/attention/README.md) |
| Understand the block-level design philosophy | [`docs/performance_philosophy.md`](docs/performance_philosophy.md) |
| Understand warp pipelining | [`docs/warp_pipelining.md`](docs/warp_pipelining.md) |
| Build a mental model for LDS or HBM throughput | [`docs/lds_throughput.md`](docs/lds_throughput.md), [`docs/memory_bandwidth_model.md`](docs/memory_bandwidth_model.md) |
| Understand matrix-unit efficiency | [`docs/mfma_efficiency.md`](docs/mfma_efficiency.md) |
| Regenerate the checked-in IR dumps | [`docs/regenerating_ir_dumps.md`](docs/regenerating_ir_dumps.md) |
| Visualize a blocked / dot operand / LDS layout | `layout_plot/` |
| Automate rocprof, collect counters, build perf tables | `scripts/` |
| See what changed with a Triton or compiler bump | [`CHANGELOG.md`](CHANGELOG.md) |
| See what is planned next | [`ROADMAP.md`](ROADMAP.md) |

## The tutorial progression

| Kernel | Data type | What it adds |
|---|---|---|
| `a16w16` | FP16 | The foundation: all techniques introduced across the version series |
| `a8w8` | 8-bit | Same design adapted to 8-bit compute |
| `a4w4` | MXFP4 | Adds the scale pipeline and the LDS port contention that comes with it |
| `attention` | FP16 / BF16 | Flash Attention forward: matrix and vector instructions co-executing, with lazy softmax rescale |

The `a16w16` series is the tutorial. The other GEMM variants are what the same design looks like once the data type changes, and each assumes you have read the previous one. `attention` comes last: it reuses the warp pipeline from the inter-wave kernels and asks what changes when the work competing for the SIMD is arithmetic rather than memory.

## What's next

The tutorial currently covers GEMM for 16-bit, 8-bit, and MXFP4 compute, plus Flash Attention forward (prefill). Planned additions are memory-bound GEMM, Flash Attention decode, and an MXFP4 mixture-of-experts (MoE) kernel. See [`ROADMAP.md`](ROADMAP.md).

## Contributing and formatting

Python formatting is configured in `pyproject.toml` with black and ruff at a 100-character line length targeting Python 3.10, and a format check runs in CI. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for contributor guidance, [`SECURITY.md`](SECURITY.md) for reporting issues, and [`SUPPORT.md`](SUPPORT.md) for help.

## License

MIT. See [`LICENSE`](LICENSE).
