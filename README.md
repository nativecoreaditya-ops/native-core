# NATIVE-CORE: INT4 decode kernel benchmarks

NATIVE-CORE is a closed-source CUDA kernel for W4A16 (INT4 weights, FP16 activations) LLM decode at batch size 1 to 4. This repository holds the benchmark method and results. The kernel source is not included.
**Send me your layer shapes and GPU. I will run the same benchmark on them and send you a tokens/$ report within 48 hours. Free.**

Contact: nativecore.aditya@gmail.com

Tested on: A100 and L4. H200 results are in progress.

## Kernel design (summary)
- One warp per output row; 128-bit loads (32 INT4 weights each)
- One scale per 128 weights, FP32 accumulation, warp-shuffle reduction
- Activation vector tiled in shared memory and reused by all warps
- Templated on batch size M (1, 2, 4): each weight is read once and reused for M tokens

## Benchmark method
- 23 real LLM layer shapes
- Rotating 512 MB weight copies, so every run reads from DRAM, not L2 cache
- Median of 3 x 100 iterations
- Output checked against a CPU reference on 64 rows
- Baseline: Marlin (vLLM)

## Results vs Marlin
| GPU / case | Result |
|---|---|
| A100, small matrices (for example KV projections) | NATIVE-CORE 2.0 to 3.6x faster |
| A100, large shapes, batch 1 | Marlin 1.4 to 1.6x faster |
| A100, batch 4 | Marlin 3 to 5x faster |
| L4, large layers | On par |

## Known gaps and next steps
- Large shapes: the kernel does not overlap loading and computing yet; a prefetch pipeline is being tested.
- Batch 4 and above: needs a tensor-core path.
- Nsight Compute profiling (DRAM throughput, occupancy) is in progress.

## Contact
Open to contract kernel and benchmarking work (12 to 15 hours per week).
Free benchmark of one layer shape within 48 hours: nativecore.aditya@gmail.com
