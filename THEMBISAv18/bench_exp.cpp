// Standalone benchmark: LUT exp(-x) vs std::exp(-x)
// Build: clang++ -std=c++14 -O3 -march=native -ffast-math -o bench_exp bench_exp.cpp

#include "ExpTable.h"
#include <cstdio>
#include <cmath>
#include <ctime>

ExpTable g_exp_table;

int main()
{
    g_exp_table.init();

    // Accuracy: exp_neg (Hermite)
    printf("=== Accuracy: exp_neg (cubic Hermite) ===\n");
    double max_abs = 0, max_rel = 0, wx_a = 0, wx_r = 0;
    for (double x = 0.0; x < 37.0; x += 0.00001) {
        double exact = std::exp(-x);
        double approx = g_exp_table.exp_neg(x);
        double ae = std::fabs(approx - exact);
        double re = (exact > 1e-300) ? ae / exact : 0.0;
        if (ae > max_abs) { max_abs = ae; wx_a = x; }
        if (re > max_rel) { max_rel = re; wx_r = x; }
    }
    printf("  abs: %.3e @ x=%.5f   rel: %.3e @ x=%.5f\n", max_abs, wx_a, max_rel, wx_r);

    // Accuracy: exp_neg_linear
    printf("\n=== Accuracy: exp_neg_linear ===\n");
    max_abs = 0; max_rel = 0;
    for (double x = 0.0; x < 37.0; x += 0.00001) {
        double exact = std::exp(-x);
        double approx = g_exp_table.exp_neg_linear(x);
        double ae = std::fabs(approx - exact);
        double re = (exact > 1e-300) ? ae / exact : 0.0;
        if (ae > max_abs) { max_abs = ae; wx_a = x; }
        if (re > max_rel) { max_rel = re; wx_r = x; }
    }
    printf("  abs: %.3e @ x=%.5f   rel: %.3e @ x=%.5f\n", max_abs, wx_a, max_rel, wx_r);

    // Accuracy: one_minus_exp_neg
    printf("\n=== Accuracy: one_minus_exp_neg (Hermite + Taylor) ===\n");
    max_abs = 0; max_rel = 0;
    for (double x = 1e-10; x < 37.0; x += 0.00001) {
        double exact = -std::expm1(-x); // accurate 1 - exp(-x)
        double approx = g_exp_table.one_minus_exp_neg(x);
        double ae = std::fabs(approx - exact);
        double re = (exact > 1e-300) ? ae / exact : 0.0;
        if (ae > max_abs) { max_abs = ae; wx_a = x; }
        if (re > max_rel) { max_rel = re; wx_r = x; }
    }
    printf("  abs: %.3e @ x=%.5f   rel: %.3e @ x=%.5f\n", max_abs, wx_a, max_rel, wx_r);

    // Speed benchmark
    const int ITERS = 100000000;
    volatile double sink = 0.0;
    printf("\n=== Speed (%d calls, x in [0,20]) ===\n", ITERS);

    clock_t t0, t1;
    double sum, elapsed;

    // std::exp
    t0 = clock();
    sum = 0.0;
    for (int i = 0; i < ITERS; i++) {
        sum += std::exp(-(double)i / ITERS * 20.0);
    }
    t1 = clock(); sink = sum;
    double baseline = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("  std::exp(-x):            %.3f s\n", baseline);

    // LUT Hermite
    t0 = clock();
    sum = 0.0;
    for (int i = 0; i < ITERS; i++) {
        sum += g_exp_table.exp_neg((double)i / ITERS * 20.0);
    }
    t1 = clock(); sink = sum;
    elapsed = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("  LUT Hermite:             %.3f s  (%.1fx)\n", elapsed, baseline/elapsed);

    // LUT linear
    t0 = clock();
    sum = 0.0;
    for (int i = 0; i < ITERS; i++) {
        sum += g_exp_table.exp_neg_linear((double)i / ITERS * 20.0);
    }
    t1 = clock(); sink = sum;
    elapsed = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("  LUT linear:              %.3f s  (%.1fx)\n", elapsed, baseline/elapsed);

    // 1 - exp(-x) variants
    printf("\n=== Speed: 1 - exp(-x) ===\n");

    t0 = clock();
    sum = 0.0;
    for (int i = 0; i < ITERS; i++) {
        sum += 1.0 - std::exp(-(double)i / ITERS * 20.0);
    }
    t1 = clock(); sink = sum;
    baseline = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("  1-std::exp(-x):          %.3f s\n", baseline);

    t0 = clock();
    sum = 0.0;
    for (int i = 0; i < ITERS; i++) {
        sum += g_exp_table.one_minus_exp_neg((double)i / ITERS * 20.0);
    }
    t1 = clock(); sink = sum;
    elapsed = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("  LUT one_minus (Hermite): %.3f s  (%.1fx)\n", elapsed, baseline/elapsed);

    t0 = clock();
    sum = 0.0;
    for (int i = 0; i < ITERS; i++) {
        sum += g_exp_table.one_minus_exp_neg_linear((double)i / ITERS * 20.0);
    }
    t1 = clock(); sink = sum;
    elapsed = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("  LUT one_minus (linear):  %.3f s  (%.1fx)\n", elapsed, baseline/elapsed);

    return 0;
}
