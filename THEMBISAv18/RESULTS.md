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

### Compiler Flags (`-flto -ffast-math`)

- **LTO** (`-flto`): Link-time optimization enables cross-TU inlining and dead code
  elimination. ~1.17x speedup over `-O3` alone.
- **ffast-math** (`-ffast-math`): Allows the compiler to reorder/reassociate floating
  point operations, auto-vectorize exp/pow, and assume no NaN/Inf. ~1.11x on top of
  LTO. Combined: 1.30x over baseline.

These are compile-time flags with no runtime toggle. The baseline for all runtime
optimizations (SIMD, fast-exp, parallel) already includes LTO + ffast-math.

### Fork-based Parallelism (`--parallel`)

Each ResampleSize iteration is independent (Monte Carlo draws). Fork-based parallelism
splits iterations across N child processes, each getting a copy-on-write clone of the
full 1300+ global state. Children write results to per-worker temp directories, parent
merges outputs after all children complete.

- No shared memory, no locks, no data races
- COW means only modified pages are duplicated (minimal memory overhead)
- Workers are clamped to ResampleSize (no idle workers)
- Supported on macOS and Linux via `fork()` + POSIX `sysconf` for core detection

The key benefit is enabling much larger ResampleSize runs in practical time.
Higher ResampleSize means more Monte Carlo draws, producing tighter confidence
intervals and more accurate posterior estimates - the simulation quality improves
with parallelism, not just the speed.

**Result**: 5.1x speedup with 10 workers at ResampleSize=100 (26.5s vs 135s serial).
Parallel efficiency ~51%, limited by fork/merge overhead and COW page fault costs.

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

### Fast exp() LUT (`--fast-exp`)

exp() accounts for 41% of per-iteration runtime (~473 calls per simulation step).
Replaced all `exp()` calls with `fast_exp()`, a drop-in function that dispatches to
a lookup table with interpolation when `--fast-exp` is specified.

Two modes, each with its own table:
- **Hermite** (`--fast-exp=hermite`): 8K entries (64KB), cubic Hermite interpolation.
  ~1e-12 per-call accuracy. 168/187 golden ref exact matches, max model error ~1e-5.
- **Linear** (`--fast-exp=linear`): 4M entries (32MB), linear interpolation.
  Fewer arithmetic ops per lookup. 25/187 exact matches, max model error ~1e-5.
  Speed is flat regardless of table size (bench_exp_sizes confirms), so the large
  table buys accuracy for free.

| Mode | Per-iter (ms) | Speedup vs std::exp | Golden Exact | Max Model Error |
|------|--------------|--------------------:|-------------|-----------------|
| Baseline (std::exp) | 2.11 | 1.0x | 183/187 | -- |
| Hermite (8K, 64KB) | 1.91 | 1.10x | 168/187 | ~1e-5 |
| Linear (4M, 32MB) | 1.54 | 1.37x | 25/187 | ~1e-5 |
| Linear + SIMD | 1.48 | 1.42x | -- | ~1e-5 |

## Cumulative Optimization Results (ResampleSize=2, single-core M1 Pro)

Each row adds one optimization on top of the previous. Times are wall-clock
for ResampleSize=2 (the default), measured with `time`.

| # | Optimization Applied | Wall Time (s) | Step Uplift | Cumulative Uplift |
|---|---------------------|---------------|-------------|-------------------|
| 0 | Baseline: `-O3 -march=native` | 4.33 | -- | 1.0x |
| 1 | + LTO (`-flto`) | ~3.70 (est.) | 1.17x | 1.17x |
| 2 | + ffast-math (`-ffast-math`) | 3.33 | 1.11x | 1.30x |
| 3 | + SIMD dot products (`--simd`) | ~3.27 (est.) | 1.02x | 1.32x |
| 4 | + fast exp Hermite (`--fast-exp=hermite`) | 3.82 | 1.10x | -- |
| 4a | + fast exp linear (`--fast-exp=linear`) | 3.08 | 1.37x | 1.41x |
| 5 | + SIMD + fast exp linear | **2.96** | -- | **1.46x** |

With parallelism (ResampleSize=100, 10 workers):

| # | Optimization Applied | Wall Time (s) | Cumulative Uplift |
|---|---------------------|---------------|-------------------|
| 0 | Baseline: serial, `-O3 -march=native` | ~222 | 1.0x |
| 3 | + LTO + ffast-math + parallel=10 | **26.5** | **8.4x** |
| 5 | + all opts (parallel + simd + fast-exp=linear) | ~19 (est.) | **~12x** |

Per-iteration cost: **1.48s** (all single-core opts) vs **2.17s** (baseline) = 1.46x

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

# Fast exp via LUT (linear is fastest, hermite is most accurate)
./thembisa --fast-exp=linear
./thembisa --fast-exp=hermite
./thembisa --fast-exp          # defaults to linear

# Parallel -- auto-detect all logical cores on this machine
./thembisa --parallel

# Parallel with explicit worker count
./thembisa --parallel=N

# All optimizations
./thembisa --parallel --simd --fast-exp=linear
```

Workers are clamped to ResampleSize (no point having more workers than iterations).
Supported on macOS and Linux (uses fork + POSIX sysconf for core detection).

## Build

```
clang++ -std=c++14 -O3 -march=native -flto -ffast-math \
    -o thembisa THEMBISA.cpp StatFunctions.cpp mersenne.cpp
```
