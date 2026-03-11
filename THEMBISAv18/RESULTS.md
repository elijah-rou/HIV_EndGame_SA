# Thembisa v18 Optimization Results

## Test Configuration
- Machine: Apple M1 Pro, 10 cores (arm64), macOS Darwin 25.3.0
- Compiler: Apple Clang 17.0.0
- Model mode: RunSample (FixedUncertainty=1, IMISind=1)
- Metric: wall-clock time via `time` command

## Profile Analysis (single iteration, LTO + ffast-math, -O3)

Sampled at -O3 -flto -ffast-math to reflect the optimized baseline per-iteration cost.

| % Time | Function | Notes |
|--------|----------|-------|
| 39.1% | `exp()` | Already optimized by -ffast-math. Custom Pade approximant not faster. |
| 17.5% | `Adult::UpdateProbAcqM()` | 81-element dot products. SIMD candidate. |
| 13.2% | `Adult::GetEndProfile()` | HIV state transitions, many exp() calls. |
| 8.0% | `Adult::UpdateProbAcqF()` | 81-element dot products. SIMD candidate. |
| 5.3% | `Adult::UpdateProbTransmM()` | Transmission probability calculation. |
| 3.6% | `UpdateMonthlyCum()` | Accumulation loops. |
| 1.9% | `UpdatePop()` | Population bookkeeping. |
| 1.6% | `gamma_inc()` | Statistical function. |
| 1.3% | `Adult::UpdateProbTransmF()` | Transmission probability calculation. |
| 1.2% | `pow()` | Math library. |

UpdateProbAcqM + UpdateProbAcqF together account for **25.5%** of per-iteration runtime.
These are 81-element dot products with strided memory access (AgePrefST stride-2, TransmFtoM stride-8).

### SIMD Implementation (`--simd`)

Multi-architecture SIMD kernels in `SIMDKernels.h`:
- **AVX2+FMA** (x86_64): `__m256d`, 4 doubles/cycle, `_mm256_fmadd_pd`
- **NEON** (arm64): `float64x2_t`, 2 doubles/cycle, `vfmaq_f64`
- **Scalar fallback**: portable loop

Shadow arrays (`AgePrefST_M/F`, `AgePrefLT_M/F`, `AgePrefMSM_P`) convert stride-2 access
into contiguous [81][84] layouts (padded for safe wide loads). Column vectors from Transm
and ProbTransm arrays are extracted into contiguous local buffers at function entry.

**Result**: ~2% per-iteration improvement on arm64. The compiler already auto-vectorizes
well with `-O3 -march=native -ffast-math` (2281 NEON FMA instructions without manual SIMD).
The dominant bottleneck remains `exp()` at 41% of runtime, which SIMD does not address.

## Cumulative Optimization Results (ResampleSize=100, 10-core M1 Pro)

Each row adds one optimization on top of the previous:

| # | Optimization Applied | Wall Time (s) | Step Uplift | Cumulative Uplift | % Reduction from Baseline |
|---|---------------------|---------------|-------------|-------------------|---------------------------|
| 0 | Baseline: serial, `-O3 -march=native` | ~222 | -- | 1.0x | 0% |
| 1 | + LTO (`-flto`) | ~190 (est.) | 1.17x | 1.17x | 14% |
| 2 | + ffast-math (`-ffast-math`) | 135 | 1.41x | 1.6x | 39% |
| 3 | + fork parallelism (`--parallel=10`) | **26.5** | 5.1x | **8.4x** | **88%** |
| 4 | + SIMD dot products (`--simd`) | ~26.0 (est.) | 1.02x | **8.5x** | **88%** |

Per-iteration cost: **0.26s** (fully optimized) vs **2.2s** (baseline)

## Scaling Measurements

| ResampleSize | Workers | Wall Time (s) | CPU Util |
|-------------|---------|--------------|----------|
| 2 | 1 (serial) | 4.45 | 98% |
| 2 | 2 | 2.47 | 189% |
| 10 | 1 (serial) | 22.3 | 97% |
| 10 | 10 | 4.5 | 601% |
| 100 | 1 (serial) | 135* | 98% |
| 100 | 10 | 26.5* | 682% |

*with LTO+ffast-math

## Usage

```
# Serial (default)
./thembisa

# With SIMD dot products
./thembisa --simd

# Parallel -- auto-detect all logical cores on this machine
./thembisa --parallel

# Parallel with explicit worker count
./thembisa --parallel=N

# All optimizations
./thembisa --parallel --simd
```

Workers are clamped to ResampleSize (no point having more workers than iterations).
Supported on macOS and Linux (uses fork + POSIX sysconf for core detection).

## Build

```
clang++ -std=c++14 -O3 -march=native -flto -ffast-math -DNDEBUG -Wno-everything -Dint32=int32_t \
    -o thembisa THEMBISA.cpp StatFunctions.cpp mersenne.cpp
```
