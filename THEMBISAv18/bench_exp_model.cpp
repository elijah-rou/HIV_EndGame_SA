// Compare model-level output error for different LUT sizes
// Uses the same exp(-x) replacement pattern as the actual model
// Tests on a representative set of rate->probability conversions
//
// Build: clang++ -std=c++14 -O3 -march=native -ffast-math -o bench_exp_model bench_exp_model.cpp

#include <cmath>
#include <cstdio>
#include <cstdlib>

static const double X_MAX = 37.0;

template<int N>
struct Table {
    static constexpr double STEP = 37.0 / N;
    static constexpr double INV_STEP = (double)N / 37.0;
    double data[N + 1];

    void init() {
        for (int i = 0; i <= N; i++)
            data[i] = std::exp(-(double)i * STEP);
    }

    inline double exp_neg(double x) const {
        if (x >= X_MAX) return 0.0;
        if (x <= 0.0) return 1.0;
        double pos = x * INV_STEP;
        int i = (int)pos;
        double t = pos - i;
        return data[i] + t * (data[i + 1] - data[i]);
    }

    inline double one_minus_exp_neg(double x) const {
        if (x <= 0.0) return 0.0;
        if (x >= X_MAX) return 1.0;
        if (x < 0.04) {
            return x * (1.0 - x * (0.5 - x * (1.0/6.0 - x * (1.0/24.0 - x * (1.0/120.0)))));
        }
        return 1.0 - exp_neg(x);
    }
};

// Simulate the model's typical rate ranges for 1 - exp(-rate)
// HIV monthly acquisition rates are typically 0.0001 to 0.5
// Transmission probabilities span 0.001 to 2.0
template<int N>
void test_model_accuracy(const char* label) {
    Table<N> tbl;
    tbl.init();

    double max_rel_small = 0, max_rel_mid = 0, max_rel_large = 0;

    // Small rates (typical HIV acquisition: 0.0001 - 0.01)
    for (double r = 0.0001; r < 0.01; r += 0.00001) {
        double exact = 1.0 - std::exp(-r);
        double approx = tbl.one_minus_exp_neg(r);
        double re = std::fabs(approx - exact) / exact;
        if (re > max_rel_small) max_rel_small = re;
    }

    // Medium rates (0.01 - 0.5)
    for (double r = 0.01; r < 0.5; r += 0.0001) {
        double exact = 1.0 - std::exp(-r);
        double approx = tbl.one_minus_exp_neg(r);
        double re = std::fabs(approx - exact) / exact;
        if (re > max_rel_mid) max_rel_mid = re;
    }

    // Large rates (0.5 - 5.0, used in transmission calcs)
    for (double r = 0.5; r < 5.0; r += 0.001) {
        double exact = 1.0 - std::exp(-r);
        double approx = tbl.one_minus_exp_neg(r);
        double re = std::fabs(approx - exact) / exact;
        if (re > max_rel_large) max_rel_large = re;
    }

    printf("  %-6s  N=%-7d  %5.0f KB  small(%.0e-%.0e): %.2e  mid(%.0e-%.1f): %.2e  large(%.1f-%.1f): %.2e\n",
           label, N, (N+1)*8.0/1024.0,
           0.0001, 0.01, max_rel_small,
           0.01, 0.5, max_rel_mid,
           0.5, 5.0, max_rel_large);
}

int main()
{
    printf("Max relative error of 1-exp(-rate) by rate range:\n\n");
    test_model_accuracy<1024>("1K");
    test_model_accuracy<2048>("2K");
    test_model_accuracy<4096>("4K");
    test_model_accuracy<8192>("8K");
    test_model_accuracy<16384>("16K");
    test_model_accuracy<32768>("32K");
    test_model_accuracy<65536>("64K");
    return 0;
}
