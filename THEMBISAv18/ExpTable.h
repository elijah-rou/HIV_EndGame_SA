#pragma once

// Fast exp(-x) via lookup table with interpolation.
//
// Two modes:
//   exp_neg(x)           - returns exp(-x), cubic Hermite, ~1e-12 accuracy
//   exp_neg_linear(x)    - returns exp(-x), linear interp, ~4e-8 accuracy, faster
//   one_minus_exp_neg(x) - returns 1-exp(-x), Taylor for tiny x, Hermite otherwise
//
// Table: 8192 entries covering [0, 37]. exp(-37) < 1e-16, negligible vs 1.0.
// Memory: 64KB (fits in L1 cache).
//
// Out-of-range: x < 0 falls back to std::exp; x >= 37 returns 0.0.

#include <cmath>

struct ExpTable {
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

    // Linear interpolation: minimal arithmetic, ~4e-8 accuracy
    inline double exp_neg_linear(double x) const {
        if (x >= X_MAX) return 0.0;
        if (x <= 0.0) return (x == 0.0) ? 1.0 : std::exp(-x);

        double pos = x * INV_STEP;
        int i = (int)pos;
        double t = pos - i;
        return table[i] + t * (table[i + 1] - table[i]);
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

    // Returns 1 - exp(-x). Taylor series for tiny x to avoid cancellation.
    inline double one_minus_exp_neg(double x) const {
        if (x <= 0.0) return (x == 0.0) ? 0.0 : 1.0 - std::exp(-x);
        if (x >= X_MAX) return 1.0;

        if (x < 0.04) {
            return x * (1.0 - x * (0.5 - x * (1.0/6.0 - x * (1.0/24.0 - x * (1.0/120.0)))));
        }

        return 1.0 - exp_neg(x);
    }

    // Linear version of one_minus_exp_neg
    inline double one_minus_exp_neg_linear(double x) const {
        if (x <= 0.0) return (x == 0.0) ? 0.0 : 1.0 - std::exp(-x);
        if (x >= X_MAX) return 1.0;

        if (x < 0.04) {
            return x * (1.0 - x * (0.5 - x * (1.0/6.0 - x * (1.0/24.0 - x * (1.0/120.0)))));
        }

        return 1.0 - exp_neg_linear(x);
    }
};

extern ExpTable g_exp_table;
