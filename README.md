# CUDA MatMul

Dense FP32 matrix multiplication with **basic CUDA** and **shared-memory tiled CUDA** kernels, evaluated on one NVIDIA Tesla T4. This repository contains the implementation, reproducible experiment notebook, raw benchmark data, analysis scripts and figures from my individual GPU contribution to a four-member High Performance Computing capstone.

The project investigates how explicit block-local input reuse changes kernel execution time, and how data transfers affect end-to-end performance. It also retains variability and unsuccessful profiling evidence rather than reporting only favourable measurements.

## Recorded results

Primary campaign: square matrices, tile/block dimension 16, one unmeasured warmup and **10 measured repetitions per implementation and size**. Times below are mean ± sample standard deviation in milliseconds. Speedup is the basic mean divided by the tiled mean for the same scope.

| Matrix dimension N | Basic kernel (ms) | Tiled kernel (ms) | Kernel speedup | End-to-end speedup |
|---:|---:|---:|---:|---:|
| 512 | 0.875 ± 0.002 | 0.577 ± 0.001 | 1.516× | 1.205× |
| 1024 | 7.450 ± 0.046 | 4.720 ± 0.002 | 1.578× | 1.391× |
| 2048 | 39.604 ± 14.745 | 18.562 ± 0.450 | 2.134× | 1.727× |

**Interpretation:** the tiled kernel had a lower mean at all three primary sizes. At N=2048 the basic kernel was highly variable (CV **37.23%**, range **29.232–72.418 ms**), so the 2.134× ratio is a descriptive result from this campaign, not a precise universal speedup. The median-based ratio at that size is approximately 1.844×. No slow trials were removed.

![Primary kernel time with sample standard deviation](graphs/20261201T221800961460Z/01_primary_kernel_time.png)

End-to-end speedup is smaller because copies and host overhead remain:

![Kernel versus end-to-end timings](graphs/20261201T221800961460Z/03_kernel_vs_end_to_end.png)

## Implementations

- **Basic:** each valid thread computes one output element directly from global-memory operands and accumulates its dot product privately.
- **Tiled:** each block cooperatively loads A/B tiles into shared memory, synchronizes, accumulates, then synchronizes before replacing the tile. Out-of-range input loads use zero padding; invalid output stores are skipped. All block threads still reach the barriers.
- Tile sizes **8, 16 and 32** are compiled as template specializations. They correspond to 64, 256 and 1024 threads per block. Both kernels use the same selected block dimensions.
- The CPU calculation is an independent, double-accumulation **correctness reference**, outside the timers. It is not a measured CPU performance baseline.

These are educational FP32 kernels. They do not explicitly use Tensor Cores, cuBLAS, asynchronous transfer overlap, register tiling, MPI or multiple GPUs. GEMM relates to neural-network workloads, but this repository does not benchmark ResNet training or an inference server.

## Repository contents

| Path | Purpose |
|---|---|
| [`code/`](code/) | Verified C++/CUDA source and headers |
| [`notebooks/`](notebooks/) | Kaggle workflow; original code cells retained, outputs/session metadata cleared |
| [`scripts/`](scripts/) | CSV validation, numerical summaries and six figures |
| [`experiments/20261201T221800961460Z/`](experiments/20261201T221800961460Z/) | Selected unchanged raw trials, configurations, logs and profiler summaries |
| [`results/summary/20261201T221800961460Z/`](results/summary/20261201T221800961460Z/) | Derived timing and speedup tables |
| [`graphs/20261201T221800961460Z/`](graphs/20261201T221800961460Z/) | Six PNG figures, generated from the saved data |
| [`requirements.txt`](requirements.txt) | Pinned local Python analysis dependencies |
| [`PUBLICATION_MANIFEST_SHA256.json`](PUBLICATION_MANIFEST_SHA256.json) | SHA-256 fingerprints for the published snapshot, excluding this manifest itself |

Assessment reports, LaTeX, the personal reference manual, classroom PDFs, compiled binaries and local backups are intentionally kept outside this public repository.

## Reproduce the analysis without a GPU

Use a compatible Python environment; the recorded local analysis used **Python 3.14.4** and **Matplotlib 3.11.2**. The pinned dependencies describe that environment, not a guarantee for every Python/OS combination.

```bash
git clone https://github.com/nishantmadan10-lang/CUDA_MatMul.git
cd CUDA_MatMul
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python scripts/analyse_results.py \
  --experiment experiments/20261201T221800961460Z

python scripts/plot_results.py \
  --run-id 20261201T221800961460Z
```

The analysis validates **12 benchmark CSVs**, generating **96 timing-summary rows** and **24 speedup-summary rows**. It keeps primary, tile-sweep and order-check files separate and excludes correctness/profiler/sanitizer trials. These scripts regenerate derived files, not the original experiment measurements.

## Build and run on an NVIDIA GPU

An NVIDIA CUDA-capable GPU, compatible driver/toolkit, `nvcc` and a compatible host C++ compiler are required. Intel integrated graphics, WSL or Docker alone do not provide CUDA hardware. The recorded T4 build is:

```bash
mkdir -p build results/raw/manual
nvcc -O3 -std=c++17 -arch=sm_75 code/matmul_cuda.cu \
  -o build/matmul_cuda

# Small correctness/demo run; not the final performance campaign.
./build/matmul_cuda 33 16 2 results/raw/manual/smoke_n33_tile16.csv
```

Arguments are **N, tile dimension, measured repetitions, output CSV path**. The program performs one additional warmup for each kernel, checks every output, and exits nonzero on failure. Use the GPU architecture target appropriate to your actual device/toolkit when reproducing elsewhere.

For the complete experiment, import [`CUDA_MatMul_Kaggle_20261201T221800961460Z.ipynb`](notebooks/CUDA_MatMul_Kaggle_20261201T221800961460Z.ipynb) into Kaggle, select an available NVIDIA GPU runtime and run cells in order in a fresh session. The notebook embeds the source, records a new run/environment, runs the campaigns and creates an evidence ZIP. Do not rerun the environment-initialization cell halfway through an experiment; it changes `run_dir`. Download the ZIP and notebook before stopping the GPU session. Hardware access, profiler permissions and base-image versions can change.

## Correctness and timing definitions

Inputs use the same deterministic unsigned 32-bit generator with seeds **42 and 43**, producing signed binary fractions in **[-1,1)**. Every output is compared against a CPU reference that multiplies and accumulates in double precision:

`abs(actual - reference) <= 0.001 + 0.001 * abs(reference)`

Non-finite values fail. All recorded boundary and uninstrumented benchmark checks passed; maximum recorded absolute error was zero for these particular inputs. The boundary sweep covers **27 configurations**: nine dimensions (1, 7, 8, 9, 16, 17, 31, 32, 33) and three tiles. This does not prove correctness for every possible matrix.

| CSV scope | Meaning |
|---|---|
| `kernel` | CUDA-event interval around one kernel, with stop-event synchronization |
| `h2d_host` | Host duration of synchronous copies of A and B to the GPU |
| `d2h_host` | Host duration of the synchronous C copy back |
| `end_to_end` | Input copies, launch/event/wait overhead, completed kernel and output copy, with buffers already allocated |

Allocation, generation, CPU reference, validation and CSV writing are outside these timers. Host vectors use pageable memory. Copy-only GFLOPS and GPU `threads` fields contain zero placeholders; they are not performance measurements of copies or GPU thread counts.

GFLOP/s uses `2*N^3 / (mean_seconds*1e9)`. It is throughput calculated from mean time, not the arithmetic mean of trial GFLOPS. Error bars are **±1 within-run sample SD**, not confidence intervals. The **960 timing rows** describe four scopes for **240 measured multiplications**, not 960 independent kernel launches.

## Tile study and variability

At N=1024, tile 32 gave the lowest tiled mean among the tested configurations in both the forward and reverse tile-order rounds. However, its mean changed from **2.354 ms to 3.856 ms** between rounds (about 63.8%). Small within-run SDs therefore do not guarantee between-run stability. The implementation order remained basic then tiled in each process.

![Order check: separate rounds](graphs/20261201T221800961460Z/06_order_check_variation.png)

Possible clock/power/thermal or hosted-resource effects were not isolated. A single later GPU-state snapshot cannot identify the cause. The results do not establish measured occupancy, cache-hit gains, DRAM-traffic reduction or a hardware-counter roofline point.

## Validation and profiling evidence

- **Nsight Systems:** successful N=512, tile-16 capture. The summary has three launches per kernel (warmup plus two measured), twelve H2D copies and six D2H copies. Kernel averages in that separate instrumented trace are approximately 0.782 ms basic and 0.511 ms tiled.
- **Nsight Compute:** installed, but hardware-counter capture failed with `ERR_NVGPUCTRPERM`. The failure log is retained; no counter-based conclusions are claimed.
- **Compute Sanitizer:** memcheck reports **0 errors**; racecheck reports **0 hazards, 0 errors and 0 warnings** at N=33, tile=16. Dedicated synccheck/initcheck were not run.
- Profiler and sanitizer times are excluded from benchmark analysis. Host API waiting can overlap GPU work and must not be added to device times as separate computation.

Recorded GPU: **Tesla T4, compute capability 7.5, 15,360 MiB reported memory**, device 0 only. Driver **580.178.04**, nvcc **13.0 V13.0.88**, host g++ **13.3.0**, Nsight/Compute Sanitizer **2025.3.1.0**. The VM reports four logical Intel Xeon CPUs at 2.00 GHz. Kaggle Python was **3.13.16**, distinct from local analysis Python. Run identifiers and evidence timestamps use UTC.

## Evidence provenance

The original local evidence archive contains 116 manifest-listed files, all verified before analysis. This public repository contains a **selected subset**, preserving the published raw trial, configuration and log bytes. It omits the executable, copied source duplicates, individual small-test CSV/log files, heavy trace/SQLite intermediates, redundant graph PDFs and the detailed GPU snapshot containing device identifiers. The boundary summary and sanitizer/profiling logs retain the relevant outcomes. The source SHA-256 record links `code/` to the benchmarked build.

The public notebook is a sharing copy: its original code-cell contents remain intact, while outputs and session metadata are cleared and a reproduction introduction is added. `PUBLICATION_MANIFEST_SHA256.json` fingerprints this initial public snapshot. If files are changed later, regenerate that manifest deliberately rather than treating it as a signature or a test of future edits.

The reported software versions are recorded, not permanently frozen hosted infrastructure. No CPU-versus-GPU, OpenMP or full-model speedup is claimed by this individual contribution.

## References

- [NVIDIA CUDA C++ Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)
- [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [NVIDIA Compute Sanitizer](https://docs.nvidia.com/compute-sanitizer/ComputeSanitizer/index.html)

The capstone connects classroom topics in SIMT execution, shared-memory tiling, synchronization, profiling and performance variability. Private lecture materials are not redistributed.
