#include <vector>
#include <cstddef>

template <class T>
struct grid {
    std::vector<T> data;
    std::size_t cols;
    constexpr grid(std::size_t rows, std::size_t cols, const T& value)
        : data(rows * cols, value), cols{ cols } {}
    constexpr T* operator[](std::size_t i) noexcept {
        return &data[0] + i * cols;
    }
    constexpr const T* operator[](std::size_t i) const noexcept {
        return &data[0] + i * cols;
    }
};

void axpy(std::size_t N, double alpha, const std::vector<double>& x, std::vector<double>& y) noexcept;

double dot(std::size_t N, const std::vector<double>& x, const std::vector<double>& y) noexcept;

void axpy(std::size_t N, std::size_t M, double alpha, const grid<double>& x, grid<double>& y) noexcept;

double dot(std::size_t N, std::size_t M, const grid<double>& x, const grid<double>& y) noexcept;

void lbm(std::size_t N, std::size_t M, const std::vector<double>& f1, std::vector<double>& f2, double t) noexcept;
