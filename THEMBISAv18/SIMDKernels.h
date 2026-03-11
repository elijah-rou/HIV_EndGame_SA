#pragma once

// SIMD dot product kernels for 81-element vectors.
// All arrays must be padded to at least 84 elements (next multiple of 4)
// with trailing elements set to 0.0, so wide loads at the tail are safe.
//
// Three paths: AVX2+FMA (x86, 4 doubles/cycle), NEON (arm64, 2 doubles/cycle),
// scalar fallback.

#if defined(__AVX2__) && defined(__FMA__)
// ============================================================================
// AVX2 + FMA path (x86_64)
// ============================================================================
#include <immintrin.h>

inline double dot81_simd(const double* __restrict a, const double* __restrict b)
{
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    // 80 elements in 10 iterations of 8
    for (int i = 0; i < 80; i += 8) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i),     _mm256_loadu_pd(b + i),     acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), acc1);
    }

    acc0 = _mm256_add_pd(acc0, acc1);
    // Horizontal sum of 4 doubles
    __m128d lo = _mm256_castpd256_pd128(acc0);
    __m128d hi = _mm256_extractf128_pd(acc0, 1);
    lo = _mm_add_pd(lo, hi);
    lo = _mm_hadd_pd(lo, lo);
    return _mm_cvtsd_f64(lo) + a[80] * b[80];
}

inline void dot81_paired_simd(const double* __restrict a,
                               const double* __restrict b1,
                               const double* __restrict b2,
                               double& out1, double& out2)
{
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = _mm256_setzero_pd();
    __m256d t0 = _mm256_setzero_pd();
    __m256d t1 = _mm256_setzero_pd();

    for (int i = 0; i < 80; i += 8) {
        __m256d va0 = _mm256_loadu_pd(a + i);
        __m256d va1 = _mm256_loadu_pd(a + i + 4);
        s0 = _mm256_fmadd_pd(va0, _mm256_loadu_pd(b1 + i),     s0);
        s1 = _mm256_fmadd_pd(va1, _mm256_loadu_pd(b1 + i + 4), s1);
        t0 = _mm256_fmadd_pd(va0, _mm256_loadu_pd(b2 + i),     t0);
        t1 = _mm256_fmadd_pd(va1, _mm256_loadu_pd(b2 + i + 4), t1);
    }

    s0 = _mm256_add_pd(s0, s1);
    t0 = _mm256_add_pd(t0, t1);

    __m128d lo, hi;
    lo = _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
    lo = _mm_hadd_pd(lo, lo);
    out1 = _mm_cvtsd_f64(lo) + a[80] * b1[80];

    lo = _mm_add_pd(_mm256_castpd256_pd128(t0), _mm256_extractf128_pd(t0, 1));
    lo = _mm_hadd_pd(lo, lo);
    out2 = _mm_cvtsd_f64(lo) + a[80] * b2[80];
}

#elif defined(__aarch64__)
// ============================================================================
// NEON path (arm64 / Apple Silicon)
// ============================================================================
#include <arm_neon.h>

inline double dot81_simd(const double* __restrict a, const double* __restrict b)
{
    float64x2_t acc0 = vdupq_n_f64(0.0);
    float64x2_t acc1 = vdupq_n_f64(0.0);
    float64x2_t acc2 = vdupq_n_f64(0.0);
    float64x2_t acc3 = vdupq_n_f64(0.0);

    // 80 elements in 10 iterations of 8
    for (int i = 0; i < 80; i += 8) {
        acc0 = vfmaq_f64(acc0, vld1q_f64(a + i),     vld1q_f64(b + i));
        acc1 = vfmaq_f64(acc1, vld1q_f64(a + i + 2), vld1q_f64(b + i + 2));
        acc2 = vfmaq_f64(acc2, vld1q_f64(a + i + 4), vld1q_f64(b + i + 4));
        acc3 = vfmaq_f64(acc3, vld1q_f64(a + i + 6), vld1q_f64(b + i + 6));
    }

    acc0 = vaddq_f64(acc0, acc1);
    acc2 = vaddq_f64(acc2, acc3);
    acc0 = vaddq_f64(acc0, acc2);
    return vaddvq_f64(acc0) + a[80] * b[80];
}

inline void dot81_paired_simd(const double* __restrict a,
                               const double* __restrict b1,
                               const double* __restrict b2,
                               double& out1, double& out2)
{
    float64x2_t s0 = vdupq_n_f64(0.0);
    float64x2_t s1 = vdupq_n_f64(0.0);
    float64x2_t t0 = vdupq_n_f64(0.0);
    float64x2_t t1 = vdupq_n_f64(0.0);

    for (int i = 0; i < 80; i += 4) {
        float64x2_t va0 = vld1q_f64(a + i);
        float64x2_t va1 = vld1q_f64(a + i + 2);
        s0 = vfmaq_f64(s0, va0, vld1q_f64(b1 + i));
        s1 = vfmaq_f64(s1, va1, vld1q_f64(b1 + i + 2));
        t0 = vfmaq_f64(t0, va0, vld1q_f64(b2 + i));
        t1 = vfmaq_f64(t1, va1, vld1q_f64(b2 + i + 2));
    }

    s0 = vaddq_f64(s0, s1);
    t0 = vaddq_f64(t0, t1);
    out1 = vaddvq_f64(s0) + a[80] * b1[80];
    out2 = vaddvq_f64(t0) + a[80] * b2[80];
}

#else
// ============================================================================
// Scalar fallback
// ============================================================================

inline double dot81_simd(const double* a, const double* b)
{
    double sum = 0.0;
    for (int i = 0; i < 81; i++) sum += a[i] * b[i];
    return sum;
}

inline void dot81_paired_simd(const double* a, const double* b1, const double* b2,
                               double& out1, double& out2)
{
    out1 = 0.0;
    out2 = 0.0;
    for (int i = 0; i < 81; i++) {
        out1 += a[i] * b1[i];
        out2 += a[i] * b2[i];
    }
}

#endif
