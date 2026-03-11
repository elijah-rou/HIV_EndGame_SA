// Benchmark different LUT sizes for exp(-x) linear interpolation
// Build: clang++ -std=c++14 -O3 -march=native -ffast-math -o bench_exp_sizes bench_exp_sizes.cpp

#include <cmath>
#include <cstdio>
#include <ctime>

static const double X_MAX = 37.0;
static const int ITERS = 100000000;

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
};

template<int N>
void bench(const char* label) {
    Table<N> tbl;
    tbl.init();

    // Accuracy
    double max_rel = 0;
    for (double x = 0.0001; x < 20.0; x += 0.0001) {
        double exact = std::exp(-x);
        double approx = tbl.exp_neg(x);
        double re = std::fabs(approx - exact) / exact;
        if (re > max_rel) max_rel = re;
    }

    // Speed
    volatile double sink = 0;
    clock_t t0 = clock();
    double sum = 0;
    for (int i = 0; i < ITERS; i++) {
        sum += tbl.exp_neg((double)i / ITERS * 20.0);
    }
    clock_t t1 = clock();
    sink = sum;
    double elapsed = (double)(t1 - t0) / CLOCKS_PER_SEC;

    printf("  %-12s  N=%-7d  %6.0f KB  rel_err=%.2e  %.3f s\n",
           label, N, (N+1)*8.0/1024.0, max_rel, elapsed);
}

int main()
{
    // Baseline
    volatile double sink = 0;
    clock_t t0 = clock();
    double sum = 0;
    for (int i = 0; i < ITERS; i++) {
        sum += std::exp(-(double)i / ITERS * 20.0);
    }
    clock_t t1 = clock();
    sink = sum;
    double baseline = (double)(t1 - t0) / CLOCKS_PER_SEC;
    printf("  std::exp       baseline                          %.3f s\n", baseline);

    bench<1024>("1K");
    bench<2048>("2K");
    bench<4096>("4K");
    bench<8192>("8K");
    bench<16384>("16K");
    bench<32768>("32K");
    bench<65536>("64K");
    bench<131072>("128K");
    bench<262144>("256K");

    return 0;
}
