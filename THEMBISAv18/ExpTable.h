#pragma once

// Fast exp(-x) via lookup table with interpolation.
//
// Two table sizes:
//   HermiteExpTable: 8192 entries (64KB), cubic Hermite, ~1e-12 accuracy
//   LinearExpTable: 262144 entries (2MB), linear interp, ~2.4e-9 accuracy
//
// Both cover [0, 37]. exp(-37) < 1e-16, negligible vs 1.0.
// Out-of-range: x < 0 falls back to std::exp; x >= 37 returns 0.0.

#include <cmath>

// Hermite table: small, high accuracy via cubic interpolation
struct HermiteExpTable {
    static const int N = 8192;
    static constexpr double X_MAX = 37.0;
    static constexpr double STEP = X_MAX / N;
    static constexpr double INV_STEP = (double)N / X_MAX;

    double table[N + 1];

    void init() {
        for (int i = 0; i <= N; i++) {
            table[i] = std::exp(-(double)i * STEP);
        }
    }

    // Cubic Hermite interpolation: ~1e-12 accuracy
    // Uses f'(x) = -f(x) so derivatives are free from table values
    inline double exp_neg(double x) const {
        if (x >= X_MAX) return 0.0;
        if (x <= 0.0) return (x == 0.0) ? 1.0 : std::exp(-x);

        double pos = x * INV_STEP;
        int i = (int)pos;
        double t = pos - i;

        double f0 = table[i];
        double f1 = table[i + 1];
        double d0 = -f0 * STEP;
        double d1 = -f1 * STEP;

        double t2 = t * t;
        double t3 = t2 * t;
        return (2.0*t3 - 3.0*t2 + 1.0)*f0 + (t3 - 2.0*t2 + t)*d0 +
               (-2.0*t3 + 3.0*t2)*f1 + (t3 - t2)*d1;
    }

    // Drop-in replacement for std::exp(x)
    inline double fast_exp(double x) const {
        if (x >= 0.0) return std::exp(x);
        return exp_neg(-x);
    }
};

// Linear table: large, fast, accuracy from sheer density
struct LinearExpTable {
    static const int N = 4194304;
    static constexpr double X_MAX = 37.0;
    static constexpr double STEP = X_MAX / N;
    static constexpr double INV_STEP = (double)N / X_MAX;

    double table[N + 1];

    void init() {
        for (int i = 0; i <= N; i++) {
            table[i] = std::exp(-(double)i * STEP);
        }
    }

    // Linear interpolation: 2 loads + 1 lerp
    inline double exp_neg(double x) const {
        if (x >= X_MAX) return 0.0;
        if (x <= 0.0) return (x == 0.0) ? 1.0 : std::exp(-x);

        double pos = x * INV_STEP;
        int i = (int)pos;
        double t = pos - i;
        return table[i] + t * (table[i + 1] - table[i]);
    }

    // Drop-in replacement for std::exp(x)
    inline double fast_exp(double x) const {
        if (x >= 0.0) return std::exp(x);
        return exp_neg(-x);
    }
};

extern HermiteExpTable g_hermite_table;
extern LinearExpTable g_linear_table;
