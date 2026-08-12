#include "benchmark_kernel.hpp"

void axpy(std::size_t N, double alpha, const std::vector<double>& x, std::vector<double>& y) noexcept {
    #pragma omp parallel for
    for (std::size_t i = 0; i < N; ++i) {
        y[i] += alpha * x[i];
    }
}

double dot(std::size_t N, const std::vector<double>& x, const std::vector<double>& y) noexcept {
    double res = 0.0;
    #pragma omp parallel for reduction(+:res)
    for (std::size_t i = 0; i < N; ++i) {
        res += x[i] * y[i];
    }
    return res;
}

void axpy(std::size_t N, std::size_t M, double alpha, const grid<double>& x, grid<double>& y) noexcept {
    #pragma omp parallel for
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < M; ++j) {
            y[i][j] += alpha * x[i][j];
        }
    }
}

double dot(std::size_t N, std::size_t M, const grid<double>& x, const grid<double>& y) noexcept {
    double res = 0.0;
    #pragma omp parallel for reduction(+:res)
    for (std::size_t i = 0; i < N; ++i) {
        for (std::size_t j = 0; j < M; ++j) {
            res += x[i][j] * y[i][j];
        }
    }
    return res;
}

static void lbm_impl(int N, int M, const double* f1, double* f2, double t) noexcept {
    constexpr double w0 = 4.0/9.0;
    constexpr double w1 = 1.0/9.0;
    constexpr double w5 = 1.0/36.0;

    const double inv_t = 1.0 / t;
    const double omt   = 1.0 - inv_t;

    #pragma omp parallel for
    for (int y = 1; y < N-1; ++y) {
        // 9-directional streaming source base offset
        // k=0: ( 0,  0), k=1: ( 1, 0), k=2: ( 0,  1), k=3: (-1, 0), k=4: ( 0, -1)
        // k=5: ( 1,  1), k=6: (-1, 1), k=7: (-1, -1), k=8: ( 1, -1)
        const int o0 = 0*N*M +  y   *M;
        const int o1 = 1*N*M +  y   *M - 1;
        const int o2 = 2*N*M + (y-1)*M;
        const int o3 = 3*N*M +  y   *M + 1;
        const int o4 = 4*N*M + (y+1)*M;
        const int o5 = 5*N*M + (y-1)*M - 1;
        const int o6 = 6*N*M + (y-1)*M + 1;
        const int o7 = 7*N*M + (y+1)*M + 1;
        const int o8 = 8*N*M + (y+1)*M - 1;

        #pragma _NEC ivdep
        for (int x = 1; x < M-1; ++x) {
            const double t0 = f1[x + o0];
            const double t1 = f1[x + o1];
            const double t2 = f1[x + o2];
            const double t3 = f1[x + o3];
            const double t4 = f1[x + o4];
            const double t5 = f1[x + o5];
            const double t6 = f1[x + o6];
            const double t7 = f1[x + o7];
            const double t8 = f1[x + o8];

            // p = Σ tmp[k]
            const double p = t0 + t1 + t2 + t3 + t4 + t5 + t6 + t7 + t8;

            // u = 1/p Σ cx[k] * tmp[k]   cx = {0, 1, 0,-1, 0, 1,-1,-1, 1}
            //    only cx≠0:  +t1 -t3 +t5 -t6 -t7 +t8
            const double u = ((t1 + t5 + t8) - (t3 + t6 + t7)) / p;

            // v = 1/p Σ cy[k] * tmp[k]   cy = {0, 0, 1, 0,-1, 1, 1,-1,-1}
            //    only cy≠0:  +t2 -t4 +t5 +t6 -t7 -t8
            const double v = ((t2 + t5 + t6) - (t4 + t7 + t8)) / p;

            const double base  = 1.0 - 1.5 * (u*u + v*v);          // common term for all feq

            // each direction's feq = w * p * (1 + 3*cu + 4.5*cu^2 - 1.5*(u^2+v^2))
            // the value of cu differs by direction, so it's expanded

            // k=0: cx=0, cy=0,  cu = 0
            //   feq0 = w0 * p * base
            const double feq0 = w0 * p * base;

            // k=1: cx= 1, cy= 0, cu =  u
            //   feq1 = w1 * p * (base + 3*u + 4.5*u*u)
            const double feq1 = w1 * p * (base + 3.0*u + 4.5*u*u);
            // k=3: cx=-1, cy= 0, cu = -u
            //   feq3 = w1 * p * (base - 3*u + 4.5*u*u)
            const double feq3 = w1 * p * (base - 3.0*u + 4.5*u*u);

            // k=2: cx= 0, cy= 1, cu =  v
            const double feq2 = w1 * p * (base + 3.0*v + 4.5*v*v);
            // k=4: cx= 0, cy=-1, cu = -v
            const double feq4 = w1 * p * (base - 3.0*v + 4.5*v*v);

            // k=5: cx= 1, cy= 1, cu = u+v
            // const double upv = u + v;
            #define upv (u + v)
            const double feq5 = w5 * p * (base + 3.0*upv + 4.5*upv*upv);
            // k=7: cx=-1, cy=-1, cu = -(u+v)
            const double feq7 = w5 * p * (base - 3.0*upv + 4.5*upv*upv);

            // k=6: cx=-1, cy= 1, cu = -u+v = v-u
            // const double vmu = v - u;
            #define vmu (v - u)
            const double feq6 = w5 * p * (base + 3.0*vmu + 4.5*vmu*vmu);
            // k=8: cx= 1, cy=-1, cu = u-v = -(v-u)
            const double feq8 = w5 * p * (base - 3.0*vmu + 4.5*vmu*vmu);

            // collision + streaming: f2[idx] = tmp * omt + feq * inv_t
            f2[x + o0] = t0 * omt + feq0 * inv_t;
            f2[x + o1] = t1 * omt + feq1 * inv_t;
            f2[x + o2] = t2 * omt + feq2 * inv_t;
            f2[x + o3] = t3 * omt + feq3 * inv_t;
            f2[x + o4] = t4 * omt + feq4 * inv_t;
            f2[x + o5] = t5 * omt + feq5 * inv_t;
            f2[x + o6] = t6 * omt + feq6 * inv_t;
            f2[x + o7] = t7 * omt + feq7 * inv_t;
            f2[x + o8] = t8 * omt + feq8 * inv_t;
        }
    }
}

void lbm(std::size_t N, std::size_t M, const std::vector<double>& f1, std::vector<double>& f2, double t) noexcept {
    lbm_impl(static_cast<int>(N), static_cast<int>(M), f1.data(), f2.data(), t);
}
