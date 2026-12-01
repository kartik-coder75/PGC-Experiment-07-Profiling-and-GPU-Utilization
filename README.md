# Experiment 7: Profiling and GPU Utilization

**Course:** Parallel and GPU Computing (PGC), KLE Technological University
**Platform:** Single-GPU workstation, NVIDIA GeForce RTX 5060 Ti, PyTorch + CUDA
**Date performed:** 1 December 2026

> Profile a GPU workload to find where time is lost, then improve utilization by overlapping host-to-device data transfer with computation using pinned memory and two CUDA streams.

---

## Table of Contents

1. [Aim](#1-aim)
2. [Learning Outcomes](#2-learning-outcomes)
3. [Background](#3-background)
4. [System Architecture](#4-system-architecture)
5. [Environment and Setup](#5-environment-and-setup)
6. [Repository Structure](#6-repository-structure)
7. [Code Walkthrough](#7-code-walkthrough)
8. [Procedure](#8-procedure)
9. [Results](#9-results)
10. [Analysis and Discussion](#10-analysis-and-discussion)
11. [Bottlenecks Found and Fixes Applied](#11-bottlenecks-found-and-fixes-applied)
12. [Conclusion](#12-conclusion)
13. [Troubleshooting](#13-troubleshooting)
14. [Viva Questions and Answers](#14-viva-questions-and-answers)

---

## 1. Aim

Profile a GPU workload to find where time is lost, then improve utilization by overlapping data transfer with computation.

## 2. Learning Outcomes

- Capture a timeline of a GPU program and identify idle GPU gaps and host-device data transfers.
- Classify each kernel as compute-bound or memory-bound using arithmetic intensity.
- Apply pinned host memory and two CUDA streams to overlap copy with compute.
- Quantify the improvement using GPU utilization and total run time.

---

## 3. Background

### 3.1 GPU utilization
A GPU is useful only while a kernel is running. Time spent waiting for data, for the CPU, or for a previous step is idle time. Because GPU jobs are billed by the hour, idle time is wasted money.

### 3.2 Where time is lost
In a simple program every batch does: **copy to GPU, run kernels, copy result back**, and each step waits for the previous one. While the copy engine moves data the compute units sit idle, and while kernels run the copy engine sits idle.

### 3.3 Pageable vs pinned memory

| Property | Pageable memory | Pinned (page-locked) memory |
|---|---|---|
| Can the OS move it? | Yes | No |
| Transfer path | Driver copies to a hidden pinned staging buffer, then DMA to GPU | GPU DMA engine reads it directly |
| Speed | Slower | Faster |
| `non_blocking=True` copies | Not truly asynchronous | Return immediately |

### 3.4 CUDA streams
Work in one stream runs in order; work in different streams may run at the same time. With a **copy stream** and a **compute stream**, the copy of batch *i+1* can run while kernels process batch *i*. Two device buffers (double buffering) and CUDA events keep the two streams correct.

### 3.5 Compute-bound vs memory-bound
**Arithmetic intensity (AI)** = FLOPs performed / bytes moved from GPU memory.
**Ridge point** = peak FLOP/s / peak memory bandwidth.
AI above the ridge point means compute-bound; below it means memory-bound.

For this GPU (RTX 5060 Ti, spec-sheet values: about 23.7 TFLOP/s FP32 and 448 GB/s memory bandwidth):

```
Ridge point = 23,700 GFLOP/s / 448 GB/s ≈ 53 FLOP/byte
```

---

## 4. System Architecture

### 4.1 Workload

Each batch is a `16384 x 1024` FP32 matrix (64 MB / 67.1 MB). The GPU work per batch, repeated `reps = 3` times, is:

```
y = y @ W          (GEMM, 1024x1024 weights)  -> compute-bound
y = relu(y)        (element-wise)             -> memory-bound
y = y * 0.5 + 1.0  (two element-wise kernels) -> memory-bound
result = y.sum(dim=1)  (reduction)            -> memory-bound
```

### 4.2 Baseline pipeline (pageable memory, one stream, blocking copies)

```mermaid
flowchart LR
    A[Host batch<br/>pageable RAM] -->|blocking H2D<br/>staging buffer| B[GPU memory]
    B --> C[GEMM + element-wise<br/>+ reduction kernels]
    C -->|blocking D2H<br/>CPU waits| D[Host result]
    D --> A
```

Every stage waits for the previous one, so the timeline is strictly serial:

```
Copy engine : [ H2D copy ]                    [ H2D copy ]
Compute SMs :              [   kernels   ]                 [   kernels   ]
              |---------- batch i ---------|---------- batch i+1 --------|
                 GPU compute idle during every copy
```

### 4.3 Optimized pipeline (pinned memory, two streams, double buffering)

```mermaid
flowchart LR
    H[Host batches<br/>pinned RAM] -->|async H2D| BA[Device buffer 0]
    H -->|async H2D| BB[Device buffer 1]
    subgraph copy_stream[Copy stream]
      H
    end
    subgraph compute_stream[Compute stream]
      BA --> K[Kernels]
      BB --> K
    end
    K -->|async D2H| O[Pinned output buffer]
```

Intended timeline (copy of batch *i+1* hidden behind kernels of batch *i*):

```
Copy stream    : [c0][c1]      [c2]      [c3]
Compute stream :     [ kernels b0 ][ kernels b1 ][ kernels b2 ]
```

### 4.4 Synchronization with events

| Event | Recorded on | Meaning | Waited on by |
|---|---|---|---|
| `copied[k]` | copy stream | Buffer *k* has been filled | compute stream (before kernels) |
| `freed[k]` | compute stream | Kernels finished reading buffer *k*, it can be overwritten | copy stream (before next copy into *k*) |

Without these events there is a data race: a buffer could be overwritten while kernels still read it, or read before it is filled.

---

## 5. Environment and Setup

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 5060 Ti |
| Compute capability | 12.0 |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cu130 |
| CUDA (PyTorch build) | 13.0 |
| Profiler | `torch.profiler` (Kineto), Chrome trace JSON |
| Trace viewer | Perfetto (ui.perfetto.dev) |
| Editor / shell | VS Code, Windows PowerShell |

Setup check:

```powershell
python --version
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
python -c "import torch; print('PyTorch:',torch.__version__); print('CUDA:',torch.version.cuda); print('GPU Capability:',torch.cuda.get_device_capability(0))"
```

Observed output:

```
Python 3.12.10
True NVIDIA GeForce RTX 5060 Ti
PyTorch: 2.14.1+cu130
CUDA: 13.0
GPU Capability: (12, 0)
```

Installing PyTorch: pick the command for your CUDA version from pytorch.org. RTX 50-series (Blackwell) GPUs need a recent CUDA build (this run used `cu130`); the older `cu121` build in the manual does not support them.

Before running, close other GPU applications so they do not disturb the readings, and have about 2 GB of free GPU memory.

---

## 6. Repository Structure

```
PGC_Experiment7/
├── gpu_workload.py        # workload: baseline and optimized versions
├── analyze_trace.py       # utilization / idle-gap report from Chrome traces
├── trace_baseline.json    # profiler trace of the baseline run
├── trace_optimized.json   # profiler trace of the optimized run
└── README.md
```

---

## 7. Code Walkthrough

### 7.1 `gpu_workload.py`

| Function | Role |
|---|---|
| `make_weights(n)` | Creates the `n x n` weight matrix on the GPU (fixed seed). |
| `make_host_batches(rows, cols, pinned, unique=4)` | Creates 4 host batches reused in a cycle; calls `.pin_memory()` only when `pinned=True`. |
| `compute(x, w, reps)` | GPU work for one batch: GEMM, ReLU, in-place multiply and add, then row-wise sum. |
| `run_baseline(...)` | Pageable memory, default stream, blocking `.cuda()` and `.cpu()` for every batch. |
| `run_optimized(...)` | Pinned memory, copy stream + compute stream, two device buffers, `copied`/`freed` events, non-blocking D2H into a pinned output buffer, one `synchronize()` at the end. |
| `main()` | Parses arguments, runs a 3-batch warm-up, times the full run, optionally profiles `--profile-batches` batches and exports `trace_<mode>.json`. |

Command-line options:

| Option | Default | Description |
|---|---|---|
| `--mode` | required | `baseline` or `optimized` |
| `--batches` | 200 | Number of batches in the timed run |
| `--rows` | 16384 | Rows per batch |
| `--cols` | 1024 | Columns per batch (also GEMM size) |
| `--reps` | 3 | GEMM + element-wise repetitions per batch |
| `--profile` | off | Record a profiler trace |
| `--profile-batches` | 10 | Batches captured in the trace |

### 7.2 `analyze_trace.py`
Reads the Chrome trace, merges kernel intervals and memcpy intervals, and reports: profile window, kernel busy time, copy busy time, GPU kernel utilization (busy / window), copy/kernel overlap, number and total length of idle gaps longer than 50 microseconds, and a baseline-vs-optimized comparison when two traces are given.

---

## 8. Procedure

1. **Check the environment** (Section 5).
2. **Time both versions** without the profiler:
   ```powershell
   python gpu_workload.py --mode baseline
   python gpu_workload.py --mode optimized
   ```
3. **Profile the baseline** (creates `trace_baseline.json`, about 511 KB):
   ```powershell
   python gpu_workload.py --mode baseline --profile
   ```
4. **Read the timeline**: open `trace_baseline.json` at ui.perfetto.dev and look at the CPU thread and the CUDA stream rows. Memcpy slices are transfers, `aten::mm` / element-wise slices are computation.
5. **Run the analyzer**:
   ```powershell
   python analyze_trace.py trace_baseline.json
   ```
6. **Classify kernels** using arithmetic intensity (Section 9.3).
7. **Profile the optimized version** (creates `trace_optimized.json`) and check the checksum:
   ```powershell
   python gpu_workload.py --mode optimized --profile
   ```
8. **Compare both runs**:
   ```powershell
   python analyze_trace.py trace_baseline.json trace_optimized.json
   ```

---

## 9. Results

### 9.1 Run time and throughput (200 batches, 64 MB per batch)

| Metric | Baseline | Optimized | Change |
|---|---|---|---|
| GPU | RTX 5060 Ti | RTX 5060 Ti | - |
| Total time | 4.6142 s | 3.0136 s | **1.53x faster** |
| Time per batch | 23.07 ms | 15.07 ms | -8.00 ms (-34.7 %) |
| Throughput | 43.34 batches/s | 66.37 batches/s | +53.1 % |
| Checksum | 4165389600 | 4165389056 | Match (relative difference about 1.3e-7) |
| Host-to-device copy type | Pageable | Pinned | - |

The checksums agree to about 7 significant digits. The tiny difference in the last digits comes from floating-point summation order, so the optimized version is numerically correct.

### 9.2 Profiler results (10 profiled batches)

**Memory copies (host to device, per call, 67.1 MB each)**

| Metric | Baseline (Pageable) | Optimized (Pinned) | Change |
|---|---|---|---|
| Memcpy HtoD calls | 10 | 10 | - |
| Memcpy HtoD total | 120.850 ms | 49.832 ms | 2.43x less |
| Memcpy HtoD average | 12.085 ms | 4.983 ms | 2.43x faster |
| Effective bandwidth | about 5.6 GB/s | about 13.5 GB/s | 2.43x |
| Memcpy DtoH average (64 KB result) | 6.368 microseconds | 5.872 microseconds | similar (tiny) |

**Kernel and CPU time**

| Metric | Baseline | Optimized |
|---|---|---|
| Self CPU time total | 404.675 ms | 252.735 ms |
| Self CUDA time total | 214.382 ms | 141.820 ms |
| `aten::mm` avg CUDA time (30 calls) | 2.025 ms | 2.006 ms |
| `aten::mul_` avg (30 calls) | 358.693 microseconds | 343.910 microseconds |
| `aten::add_` avg (30 calls) | 349.152 microseconds | 344.698 microseconds |
| `aten::clamp_min` (ReLU) avg (30 calls) | 332.052 microseconds | 323.752 microseconds |
| `aten::sum` avg (10 calls) | 152.068 microseconds | 137.438 microseconds |

Kernel time is essentially unchanged between the two versions. The saving comes from the copies and from removing CPU waiting.

### 9.3 Kernel classification (arithmetic intensity)

Ridge point of the RTX 5060 Ti is about **53 FLOP/byte**.

**GEMM worked calculation**

```
FLOPs = 2 x 16384 x 1024 x 1024                 = 34.4 GFLOP
Bytes = (16384x1024 + 1024x1024 + 16384x1024) x 4 = 138 MB
AI    = 34.4 G / 138 M                          ≈ 249 FLOP/byte   (> 53, compute-bound)
```

| Kernel (profiler name) | Calls | Total time (baseline) | FLOPs | Bytes moved | AI (FLOP/B) | Label | Measured performance |
|---|---|---|---|---|---|---|---|
| `cutlass_80_simt_sgemm_128x128` (`aten::mm`) | 30 | 60.751 ms | 34.4 G per call | about 138 MB | about 249 | **Compute-bound** | about 17.0 TFLOP/s (about 72 % of peak) |
| ReLU (`aten::clamp_min`) | 30 | 9.962 ms | 16.8 M | 134 MB | 0.125 | **Memory-bound** | about 404 GB/s (about 90 % of peak) |
| Multiply (`aten::mul_`) | 30 | 10.761 ms | 16.8 M | 134 MB | 0.125 | **Memory-bound** | about 374 GB/s |
| Add (`aten::add_`) | 30 | 10.475 ms | 16.8 M | 134 MB | 0.125 | **Memory-bound** | about 384 GB/s |
| Sum reduction (`reduce_kernel`) | 10 | 1.521 ms | 16.8 M | about 67 MB | 0.25 | **Memory-bound** | close to memory bandwidth |
| **Total kernel time** | | **93.470 ms** | | | | | |

The analyzer's name-based label (anything containing "gemm" / "cutlass" is compute-bound, everything else memory-bound) agrees with the calculated labels. The GEMM is far above the ridge point; every other kernel is far below it. The three element-wise kernels and the reduction together take 32.7 ms, about **35 %** of kernel time, even though they do almost no arithmetic.

### 9.4 GPU utilization from trace analysis

| Metric | Baseline | Optimized | Change |
|---|---|---|---|
| Profile window | 407.713 ms | 249.798 ms | 1.63x shorter |
| Kernel busy time | 93.468 ms | 91.928 ms | about same |
| Copy busy time | 205.176 ms | 49.980 ms | 4.1x less |
| **GPU kernel utilization (busy / window)** | **22.93 %** | **36.80 %** | **+13.87 points (1.6x)** |
| Copy / kernel overlap | 80.268 ms | 0.000 ms | see Section 10.3 |
| Idle gaps > 50 microseconds | 22 | 10 | -12 gaps |
| Total idle time | 189.271 ms | 107.026 ms | -82.245 ms (-43.5 %) |

Utilization is the kernel busy time divided by the profile window. It was computed from the Chrome traces (`analyze_trace.py`) over the 10 profiled batches. The window also includes one-time start-up work (stream and buffer creation, first copy), so steady-state utilization over the full 200-batch run is higher than these 10-batch figures.

### 9.5 Timeline observations (Perfetto)

**Baseline trace** (about 414 ms span, 510,960 byte JSON):
- Process rows: the Python process (thread 24592 with `aten::` CPU operators), and a GPU row (`stream 7`) with `Memcpy HtoD (Pageable -> Device)` slices and kernel slices.
- The CPU row shows long `aten::copy_` blocks, then one long `aten::matmul` / `aten::mm` block, then short `aten::clamp_min`, `aten::mul_`, `aten::add_` blocks and an `aten::sum`.
- On the GPU row the `Memcpy` slices are wide and the kernel slices sit in the gaps between them: the pattern is copy, kernels, tiny copy back, gap, next copy, so the GPU compute units are empty while each copy runs.
- A `cudaDeviceSynchronize` appears at the end of each run.

**Optimized trace** (about 250 ms span):
- Copies are shorter (`Memcpy HtoD (Pinned -> Device)`, about 5.0 ms instead of about 12.1 ms).
- Extra work appears at the start of the trace: 128 `cudaStreamCreateWithPriority` calls (3.2 ms CPU) and two 64 MB `aten::empty_like` allocations for the double buffers.
- Idle gaps are fewer (10 instead of 22) and shorter in total.

---

## 10. Analysis and Discussion

### 10.1 Where the baseline loses time
Per batch the baseline spends about 12.1 ms on the pageable host-to-device copy and about 9.35 ms in kernels (the 93.47 ms of kernel time over 10 batches). The sum, about 21.4 ms, closely matches the measured 23.07 ms per batch, which confirms the stages run strictly one after another. The GPU runs kernels for only about 40 % of each batch interval, and only 22.9 % of the (start-up-inclusive) profiled window.

### 10.2 What the optimization changed
1. **Pinned memory** cut each 67.1 MB transfer from 12.085 ms to 4.983 ms (about 5.6 GB/s to about 13.5 GB/s).
2. **Non-blocking D2H into a pinned output buffer** removed the per-batch `.cpu()` wait, so the CPU can queue work ahead; one `synchronize()` is done at the end.
3. **Two streams + double buffering** were added to hide the copy of batch *i+1* behind kernels of batch *i*.

### 10.3 Why the measured speedup (1.53x) is below the ideal
- **Estimated ideal:** if the copy (about 5.0 ms) were completely hidden behind compute (about 9.35 ms), each batch would take about 9.4 ms, roughly a 2.4x speedup over the baseline.
- **Measured:** 15.07 ms per batch, which is close to copy + compute (about 4.98 + 9.35 = 14.3 ms). Consistent with this, the analyzer reports **0.000 ms of copy/kernel overlap** in the optimized trace.
- So in this run the gain came mainly from pinned memory and non-blocking transfers, **not from true concurrent copy and compute**. A likely cause is the Windows WDDM driver model on a desktop GPU, which can limit copy/compute concurrency (the lab manual lists this as a known limitation; the expected outcome is a smaller speedup).
- The baseline's 80.268 ms "overlap" is not real concurrency: the trace's pageable-copy intervals (205 ms total copy busy time versus 120.9 ms of `Memcpy HtoD` in the profiler table) include driver staging/blocking time that coincides with kernel intervals, so this figure should be read as a measurement artifact of pageable transfers.
- Other contributors: the first batch copy and the last batch compute cannot be overlapped (pipeline fill and drain), and the extra stream/buffer setup shows up inside a short 10-batch profile window.

### 10.4 What now limits the program
After the fix the GEMM kernels (about 65 % of kernel time, running at about 17 TFLOP/s, roughly 72 % of FP32 peak) and the three memory-bound element-wise kernels dominate. Fusing the element-wise kernels (for example with `torch.compile`) would remove repeated reads and writes of the 64 MB tensor and is the natural next step.

---

## 11. Bottlenecks Found and Fixes Applied

| # | Bottleneck found (evidence) | Fix applied | Result |
|---|---|---|---|
| 1 | Pageable host memory: `Memcpy HtoD (Pageable -> Device)` takes 12.085 ms per 67.1 MB batch (about 5.6 GB/s) through a staging buffer | Allocate host batches with `.pin_memory()` | Copy 12.085 ms to 4.983 ms per batch (2.43x) |
| 2 | Copy and compute strictly serial: 22 idle gaps, 189.3 ms idle in a 407.7 ms window, utilization 22.93 % | Two streams + double buffering with `copied` / `freed` events | Idle gaps 22 to 10, idle time 189.3 ms to 107.0 ms, utilization 22.93 % to 36.80 %; full copy/compute overlap not observed on this system (Section 10.3) |
| 3 | Blocking `.cpu()` every batch: CPU waits for the GPU, so the next copy cannot be queued early | Non-blocking D2H into a pinned output buffer, one `synchronize()` at the end | Pipeline stays queued; CPU time 404.7 ms to 252.7 ms |
| 4 | Three separate memory-bound element-wise kernels re-read the 64 MB tensor (about 35 % of kernel time) | Not fixed in this lab (further work: kernel fusion, e.g. `torch.compile`) | Noted for discussion |

---

## 12. Conclusion

Profiling the baseline showed that the GPU was busy with kernels only 22.9 % of the profiled window, because host-to-device copies from pageable memory and the kernels ran one after another (22 idle gaps, 189 ms idle). Switching to pinned memory, non-blocking transfers and a two-stream double-buffered pipeline reduced the average copy time by 2.43x, cut idle time by 43.5 %, raised kernel utilization from 22.93 % to 36.80 %, and reduced the run time from 4.614 s to 3.014 s, a **1.53x speedup** (43.34 to 66.37 batches/s), with matching checksums.

The speedup stayed below the roughly 2.4x ideal because, on this Windows/WDDM setup, the profiler showed no concurrent copy and kernel execution, so the benefit came from faster pinned transfers rather than from full overlap. The program is now limited mainly by the compute-bound GEMM kernels and the memory-bound element-wise kernels, and kernel fusion is the recommended next optimization.

---

## 13. Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| `torch.cuda.is_available()` is `False` | Driver too old or CPU-only PyTorch installed. Update the driver; reinstall torch with the matching CUDA index URL. |
| CUDA out of memory | Use a smaller batch: `--rows 8192` (or `4096`). |
| No kernels in trace / CUPTI error | Update the GPU driver; close other profilers (Nsight, other Python sessions) and retry. |
| Optimized is not faster | Check that the copy name says `Pinned`; make sure no other program uses the GPU; on laptops use high-performance power mode and plug in the charger. |
| Copy and kernels do not overlap | GPU or driver mode (e.g. WDDM on some Windows setups) may limit concurrency; the speedup will be smaller. |
| `nvidia-smi` log has few samples | The run was too short; use `--batches 400`. |
| Checksums differ a lot | A stream/event line was edited; restore `run_optimized()` from the original file. |
| Profiler prints `profiler_start` / `profiler_stop` lines | Normal Kineto log messages, not errors. |

---

## 14. Viva Questions and Answers

**1. Define GPU utilization. Why can `nvidia-smi` show 100 % even when the GPU is not fully efficient?**
GPU utilization is the fraction of time the GPU is executing work. `nvidia-smi` reports the percentage of time during the sample period in which at least one kernel was running, regardless of how many SMs it used or how efficiently. A single small kernel occupying one SM, or a memory-starved kernel, still counts as "busy", so 100 % does not mean full efficiency.

**2. Why is pinned memory faster than pageable memory for host-to-device transfers?**
Pageable memory can be moved by the OS, so the driver must first copy it into a hidden pinned staging buffer and then DMA it to the GPU (two copies). Pinned memory is page-locked, so the GPU DMA engine reads it directly in one step, and it allows asynchronous `non_blocking=True` copies. In this run it cut the copy from 12.085 ms to 4.983 ms.

**3. Why does overlapping copy and compute need two streams, and why are two device buffers needed?**
Operations in one stream execute in order, so a copy and a kernel in the same stream can never run together; separate copy and compute streams allow it. Two device buffers are needed because while kernels read buffer *k*, the copy engine must fill the other buffer *1-k*; with a single buffer, the copy would overwrite data still in use.

**4. Define arithmetic intensity and ridge point. Is a GEMM always compute-bound? What if the matrix is tiny?**
Arithmetic intensity is FLOPs per byte moved from GPU memory. The ridge point is peak FLOP/s divided by peak bandwidth (about 53 FLOP/byte here). A GEMM is not always compute-bound: AI grows with matrix size, so a tiny GEMM does little work per byte, has low AI (below the ridge point) and is memory-bound or launch-latency-bound.

**5. After the optimization, the speedup was less than the theoretical limit. Give two reasons.**
(a) No true overlap on this system: the Windows/WDDM driver limited concurrent copy and compute (0.000 ms overlap measured), so per-batch time stayed close to copy + compute. (b) Pipeline fill and drain: the first copy and the last batch's compute cannot be overlapped, and one-time setup (stream creation, buffer allocation) is included in the short profile window. Also, the memory-bound kernels and GEMM time are unchanged by this optimization.

**6. Why must the checksum of the two versions match?**
The checksum verifies that both versions compute the same result. A faster program that gives different results is wrong, because it would indicate a race condition (for example a buffer overwritten or read too early). Here the checksums match to about 7 significant digits (4165389600 vs 4165389056), the difference coming only from floating-point summation order.

---

## How to Reproduce

```powershell
git clone <this-repository-url>
cd PGC_Experiment7

python gpu_workload.py --mode baseline
python gpu_workload.py --mode optimized

python gpu_workload.py --mode baseline  --profile
python gpu_workload.py --mode optimized --profile

python analyze_trace.py trace_baseline.json trace_optimized.json
```

Open `trace_baseline.json` and `trace_optimized.json` at [ui.perfetto.dev](https://ui.perfetto.dev) to inspect the timelines.
