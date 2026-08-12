#include <algorithm>
#include <chrono>
#include <random>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>

template <class T>
constexpr double FLOPS_PER_INTERACTION = 0;
template <>
constexpr double FLOPS_PER_INTERACTION<float> = 18 + 7;
template <>
constexpr double FLOPS_PER_INTERACTION<double> = 18 + 13;

template <class T>
void calc_acc_packed(const std::vector<T>& x, const std::vector<T>& y, const std::vector<T>& z, const std::vector<T>& m, std::vector<T>& ax, std::vector<T>& ay, std::vector<T>& az, T eps2, int N) {
#pragma _NEC optimize "-mvector-packed"
    #pragma omp parallel for
#ifndef __VE_ARCH_3__
    // ve1
    for (int block_i = 0; block_i + 511 < N; block_i += 512) {
        constexpr auto block_n = 512;
#else
    // ve3
    for (int block_i = 0; block_i < N; block_i += 512) {
        const auto block_n = std::min(512, N - block_i);
#endif
        T block_x[512];
        T block_y[512];
        T block_z[512];
        T block_ax[512];
        T block_ay[512];
        T block_az[512];
        #pragma _NEC pvreg(block_x)
        #pragma _NEC pvreg(block_y)
        #pragma _NEC pvreg(block_z)
        #pragma _NEC pvreg(block_ax)
        #pragma _NEC pvreg(block_ay)
        #pragma _NEC pvreg(block_az)

        #pragma _NEC shortloop
        for (int i = 0; i < block_n; ++i) {
            block_x[i] = x[block_i + i];
            block_y[i] = y[block_i + i];
            block_z[i] = z[block_i + i];
            block_ax[i] = 0;
            block_ay[i] = 0;
            block_az[i] = 0;
        }
        for (int j = 0; j < N; ++j) {
            const auto xj = x[j];
            const auto yj = y[j];
            const auto zj = z[j];
            const auto mj = m[j];
            #pragma _NEC shortloop
            for (int i = 0; i < block_n; ++i) {
                const auto xi = block_x[i];
                const auto yi = block_y[i];
                const auto zi = block_z[i];
                const auto dx = xj - xi;
                const auto dy = yj - yi;
                const auto dz = zj - zi;
                const auto r2 = eps2 + dx * dx + dy * dy + dz * dz;
                const auto r_inv = 1 / std::sqrt(r2);
                const auto alp = mj * r_inv * r_inv * r_inv;
                block_ax[i] += alp * dx;
                block_ay[i] += alp * dy;
                block_az[i] += alp * dz;
            }
        }
        #pragma _NEC shortloop
        for (int i = 0; i < block_n; ++i) {
            ax[block_i + i] = block_ax[i];
            ay[block_i + i] = block_ay[i];
            az[block_i + i] = block_az[i];
        }
    }
#ifndef __VE_ARCH_3__
    // ve1 needs remainder loop
    if (N % 512 != 0) {
        const auto block_i = (N / 512) * 512;
        const auto block_n = N - block_i;
        const auto block_x = &x[block_i];
        const auto block_y = &y[block_i];
        const auto block_z = &z[block_i];
        const auto block_ax = &ax[block_i];
        const auto block_ay = &ay[block_i];
        const auto block_az = &az[block_i];

        #pragma _NEC shortloop
        for (int i = 0; i < block_n; ++i) {
            block_ax[i] = 0;
            block_ay[i] = 0;
            block_az[i] = 0;
        }
        for (int j = 0; j < N; ++j) {
            const auto xj = x[j];
            const auto yj = y[j];
            const auto zj = z[j];
            const auto mj = m[j];
            #pragma _NEC shortloop
            for (int i = 0; i < block_n; ++i) {
                const auto xi = block_x[i];
                const auto yi = block_y[i];
                const auto zi = block_z[i];
                const auto dx = xj - xi;
                const auto dy = yj - yi;
                const auto dz = zj - zi;
                const auto r2 = eps2 + dx * dx + dy * dy + dz * dz;
                const auto r_inv = 1 / std::sqrt(r2);
                const auto alp = mj * r_inv * r_inv * r_inv;
                block_ax[i] += alp * dx;
                block_ay[i] += alp * dy;
                block_az[i] += alp * dz;
            }
        }
    }
#endif
}

template <class T>
void calc_acc_nopacked(const std::vector<T>& x, const std::vector<T>& y, const std::vector<T>& z, const std::vector<T>& m, std::vector<T>& ax, std::vector<T>& ay, std::vector<T>& az, T eps2, int N) {
    #pragma omp parallel for
    for (int block_i = 0; block_i < N; block_i += 256) {
        const auto block_n = std::min(256, N - block_i);
        T block_x[256];
        T block_y[256];
        T block_z[256];
        T block_ax[256];
        T block_ay[256];
        T block_az[256];
        #pragma _NEC vreg(block_x)
        #pragma _NEC vreg(block_y)
        #pragma _NEC vreg(block_z)
        #pragma _NEC vreg(block_ax)
        #pragma _NEC vreg(block_ay)
        #pragma _NEC vreg(block_az)

        #pragma _NEC shortloop
        for (int i = 0; i < block_n; ++i) {
            block_x[i] = x[block_i + i];
            block_y[i] = y[block_i + i];
            block_z[i] = z[block_i + i];
            block_ax[i] = 0;
            block_ay[i] = 0;
            block_az[i] = 0;
        }
        for (int j = 0; j < N; ++j) {
            const auto xj = x[j];
            const auto yj = y[j];
            const auto zj = z[j];
            const auto mj = m[j];
            #pragma _NEC shortloop
            for (int i = 0; i < block_n; ++i) {
                const auto xi = block_x[i];
                const auto yi = block_y[i];
                const auto zi = block_z[i];
                const auto dx = xj - xi;
                const auto dy = yj - yi;
                const auto dz = zj - zi;
                const auto r2 = eps2 + dx * dx + dy * dy + dz * dz;
                const auto r_inv = 1 / std::sqrt(r2);
                const auto alp = mj * r_inv * r_inv * r_inv;
                block_ax[i] += alp * dx;
                block_ay[i] += alp * dy;
                block_az[i] += alp * dz;
            }
        }
        #pragma _NEC shortloop
        for (int i = 0; i < block_n; ++i) {
            ax[block_i + i] = block_ax[i];
            ay[block_i + i] = block_ay[i];
            az[block_i + i] = block_az[i];
        }
    }
}

template <class T, bool Packed = false>
void calc_acc(const std::vector<T>& x, const std::vector<T>& y, const std::vector<T>& z, const std::vector<T>& m, std::vector<T>& ax, std::vector<T>& ay, std::vector<T>& az, T eps2, int N) {
    if constexpr (Packed) {
        calc_acc_packed(x, y, z, m, ax, ay, az, eps2, N);
    }
    else {
        calc_acc_nopacked(x, y, z, m, ax, ay, az, eps2, N);
    }
}

template <class T>
auto uniform_sphere(int N, T Mtot = 1, T rad = 1) {
    std::vector<T> x(N);
    std::vector<T> y(N);
    std::vector<T> z(N);
    std::vector<T> m(N);
    T mass = Mtot / T(N);
    std::mt19937_64 gen{ std::random_device{}() };
    std::uniform_real_distribution<T> dist(0, 1);
    for (int i = 0; i < N; ++i) {
        T rr = rad * std::cbrt(dist(gen));
        T prj = T(2) * dist(gen) - T(1);
        T RR = rr * std::sqrt(std::max(T(0), T(1) - prj * prj));
        T theta = T(2) * M_PI * dist(gen);
        x[i] = RR * std::cos(theta);
        y[i] = RR * std::sin(theta);
        z[i] = rr * prj;
        m[i] = mass;
    }
    return std::make_tuple(std::move(x), std::move(y), std::move(z), std::move(m));
}

template <class T>
auto ref_acc(const std::vector<T>& x, const std::vector<T>& y, const std::vector<T>& z, const std::vector<T>& m, T eps2, int N) {
#pragma _NEC optimize "-O0"

    std::vector<T> ax(N);
    std::vector<T> ay(N);
    std::vector<T> az(N);

    for (int i = 0; i < N; ++i) {
        T axi = 0;
        T ayi = 0;
        T azi = 0;
        for (int j = 0; j < N; ++j) {
            const auto dx = x[j] - x[i];
            const auto dy = y[j] - y[i];
            const auto dz = z[j] - z[i];
            const auto r2 = eps2 + dx * dx + dy * dy + dz * dz;
            const auto r_inv = 1 / std::sqrt(r2);
            const auto alp = m[j] * r_inv * r_inv * r_inv;
            axi += alp * dx;
            ayi += alp * dy;
            azi += alp * dz;
        }
        ax[i] = axi;
        ay[i] = ayi;
        az[i] = azi;
    }
    return std::make_tuple(std::move(ax), std::move(ay), std::move(az));
}

template <class T, bool Packed = false>
void check_correctness(int N = 256) {
    T eps = T(1) / T(64);
    T eps2 = eps * eps;
    auto [x, y, z, m] = uniform_sphere<T>(N);
    auto [rax, ray, raz] = ref_acc<T>(x, y, z, m, eps2, N);

    std::vector<T> gax(N);
    std::vector<T> gay(N);
    std::vector<T> gaz(N);
    calc_acc<T, Packed>(x, y, z, m, gax, gay, gaz, eps2, N);

    double num = 0.0;
    double den = 0.0;
    for (int i = 0; i < N; ++i) {
        num += (gax[i] - rax[i]) * (gax[i] - rax[i]) + (gay[i] - ray[i]) * (gay[i] - ray[i]) + (gaz[i] - raz[i]) * (gaz[i] - raz[i]);
        den += rax[i] * rax[i] + ray[i] * ray[i] + raz[i] * raz[i];
    }
    double relerr = std::sqrt(num / den);
    T tol = std::is_same_v<T, float> ? 1e-3 : 1e-10;
    std::printf("correctness check: N=%d, relative L2 error = %.3e (tol %.0e)\n",
        N, relerr, tol);
    if (relerr > tol) {
        std::fprintf(stderr, "correctness check FAILED: relerr=%f > tol=%f\n", relerr, tol);
        std::exit(1);
    }
}

template <class T, bool Packed = false>
auto bench_N(int N, double min_elapsed = 0.5) {
    T eps = T(1) / T(64);
    T eps2 = eps * eps;
    auto [x, y, z, m] = uniform_sphere<T>(N);
    std::vector<T> ax(N);
    std::vector<T> ay(N);
    std::vector<T> az(N);

    // Warm-up
    calc_acc<T, Packed>(x, y, z, m, ax, ay, az, eps2, N);

    int iter = 1;
    double elapsed = 0.0;
    while (true) {
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int _ = 0; _ < iter; ++_) {
            calc_acc<T, Packed>(x, y, z, m, ax, ay, az, eps2, N);
        }
        elapsed = (std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::high_resolution_clock::now() - t0).count()) / 1e9;
        if (elapsed >= min_elapsed) {
            break;
        }
        iter = 1 << (sizeof(int) * CHAR_BIT) - __builtin_clz(-1 + static_cast<int>(std::ceil(iter * 1.25 * min_elapsed / std::max(elapsed, 1e-9))));
    }

    double pairs = 1.0 * N * N * iter;
    double pairs_per_s = pairs / elapsed;
    double gflops = pairs_per_s * FLOPS_PER_INTERACTION<T> / 1e9;
    return std::make_tuple(iter, elapsed, pairs_per_s, gflops);
}

template <class T, bool Packed = false>
void run_bench(int N_min, int N_max) {
    int N_bins = (sizeof(int) * CHAR_BIT) - __builtin_clz(N_max / N_min);
    std::printf("JACC.jl N-body benchmark - direct all-pairs leapfrog force kernel\n");
    std::printf("  precision          : Float%ld%s\n", sizeof(T) * CHAR_BIT, Packed ? " (packed)" : "");
    std::printf("  N sweep            : %d .. %d (%d log-spaced points)\n",
        N_min, N_max, N_bins);
    std::printf("\n");

    check_correctness<T, Packed>();
    std::printf("\n");

    std::printf("%12s %8s %12s %18s %12s\n",
        "N", "iters", "time[s]", "interactions/s", "GFLOP/s");
    double peak = 0.0;
    for (int N = N_min; N <= N_max; N *= 2) {
        int iter;
        double elapsed, pairs_per_s, gflops;
        std::tie(iter, elapsed, pairs_per_s, gflops) = bench_N<T, Packed>(N, 0.5);
        peak = std::max(peak, gflops);
        std::printf("%12d %8d %12.4f %18.4e %12.3f\n",
            N, iter, elapsed, pairs_per_s, gflops);
    }
    std::printf("\n");
    std::printf("peak performance: %.3f GFLOP/s  (%.0f FLOP per interaction)\n",
        peak, FLOPS_PER_INTERACTION<T>);
}

int main(int argc, char* argv[]) {
    int N_min  = argc > 1 ? std::atoi(argv[1]) : 1024;
    int N_max  = argc > 2 ? std::atoi(argv[2]) : 1 << 20;
    // int N_bins = argc > 3 ? std::atoi(argv[3]) : 11;

    run_bench<float>(N_min, N_max);
    std::printf("\n\n");
    run_bench<float, true>(N_min, N_max);
    std::printf("\n\n");
    run_bench<double>(N_min, N_max);
}
