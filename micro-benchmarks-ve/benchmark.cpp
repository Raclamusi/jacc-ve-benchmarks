#include <vector>
#include <cstddef>
#include <cmath>

#include <benchmark/benchmark.h>

#include "benchmark_kernel.hpp"

void benchmark_1d_axpy(benchmark::State& state) {
    constexpr std::size_t SIZE = 100'000'000;
    static double alpha = 2.0;
    static std::vector<double> x(SIZE, 1.0);
    static std::vector<double> y(SIZE, 1.0);
    auto N = state.range(0);
    for (auto _ : state) {
        axpy(N, alpha, x, y);
    }
}
BENCHMARK(benchmark_1d_axpy)->RangeMultiplier(10)->Range(100, 100'000'000);

void benchmark_1d_dot(benchmark::State& state) {
    constexpr std::size_t SIZE = 100'000'000;
    static std::vector<double> x(SIZE, 1.0);
    static std::vector<double> y(SIZE, 1.0);
    auto N = state.range(0);
    for (auto _ : state) {
        auto res = dot(N, x, y);
        benchmark::DoNotOptimize(res);
    }
}
BENCHMARK(benchmark_1d_dot)->RangeMultiplier(10)->Range(100, 100'000'000);

void benchmark_2d_axpy(benchmark::State& state) {
    constexpr std::size_t SIZE = 10'000;
    static double alpha = 2.0;
    static grid<double> x(SIZE, SIZE, 1.0);
    static grid<double> y(SIZE, SIZE, 1.0);
    auto N = std::lround(std::sqrt(state.range(0)));
    for (auto _ : state) {
        axpy(N, N, alpha, x, y);
    }
}
BENCHMARK(benchmark_2d_axpy)->RangeMultiplier(10)->Range(100, 100'000'000);

void benchmark_2d_dot(benchmark::State& state) {
    constexpr std::size_t SIZE = 10'000;
    static grid<double> x(SIZE, SIZE, 1.0);
    static grid<double> y(SIZE, SIZE, 1.0);
    auto N = std::lround(std::sqrt(state.range(0)));
    for (auto _ : state) {
        auto res = dot(N, N, x, y);
        benchmark::DoNotOptimize(res);
    }
}
BENCHMARK(benchmark_2d_dot)->RangeMultiplier(10)->Range(100, 100'000'000);

void benchmark_lbm(benchmark::State& state) {
    constexpr std::size_t SIZE = 10'000;
    static std::vector<double> f1(SIZE * SIZE * 9, 2.0);
    static std::vector<double> f2(SIZE * SIZE * 9, 3.0);
    static double t = 1.0;
    auto N = std::lround(std::sqrt(state.range(0)));
    for (auto _ : state) {
        lbm(N, N, f1, f2, t);
    }
}
BENCHMARK(benchmark_lbm)->RangeMultiplier(10)->Range(100, 100'000'000);

BENCHMARK_MAIN();
