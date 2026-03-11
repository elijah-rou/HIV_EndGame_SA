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
These are 81-element dot products, well-suited for NEON SIMD (float64x2_t, 2 doubles/cycle).
Realistic target: halve the dot product cost for ~12% per-iteration speedup.

## Cumulative Optimization Results (ResampleSize=100, 10-core M1 Pro)

Each row adds one optimization on top of the previous:

| # | Optimization Applied | Wall Time (s) | Step Uplift | Cumulative Uplift | % Reduction from Baseline |
|---|---------------------|---------------|-------------|-------------------|---------------------------|
| 0 | Baseline: serial, `-O3 -march=native` | ~222 | -- | 1.0x | 0% |
| 1 | + LTO (`-flto`) | ~190 (est.) | 1.17x | 1.17x | 14% |
| 2 | + ffast-math (`-ffast-math`) | 135 | 1.41x | 1.6x | 39% |
| 3 | + fork parallelism (`--parallel=10`) | **26.5** | 5.1x | **8.4x** | **88%** |

Per-iteration cost: **0.27s** (fully optimized) vs **2.2s** (baseline)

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

# Parallel -- auto-detect all logical cores on this machine
./thembisa --parallel

# Parallel with explicit worker count
./thembisa --parallel=N
```

Workers are clamped to ResampleSize (no point having more workers than iterations).
Supported on macOS and Linux (uses fork + POSIX sysconf for core detection).

## Build

```
clang++ -std=c++14 -O3 -march=native -flto -ffast-math -DNDEBUG -Wno-everything -Dint32=int32_t \
    -o thembisa THEMBISA.cpp StatFunctions.cpp mersenne.cpp
```
