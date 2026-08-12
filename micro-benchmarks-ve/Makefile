CXX = nc++
CXXFLAGS = -std=gnu++17 -Wall -O4 -finline-functions #-g
BENCHFLAGS = -msched-none #-ftrace

all: build_dependencies bench_seq bench_par bench_omp

.PHONY: all build_dependencies clean

clean:
	$(RM) -rf benchmark/build
	$(RM) -f benchmark_kernel_seq.s benchmark_kernel_par.s benchmark_kernel_omp.s
	$(RM) -f benchmark_kernel_seq.o benchmark_kernel_par.o benchmark_kernel_omp.o
	$(RM) -f bench_seq bench_par bench_omp

build_dependencies: benchmark/build/src/libbenchmark.a

benchmark:
	git clone https://github.com/google/benchmark

benchmark/build/src/libbenchmark.a: benchmark
	cd benchmark && \
	cmake -S . -B build -DCMAKE_CXX_COMPILER=$(CXX) -DCMAKE_CXX_FLAGS="$(CXXFLAGS) -fdiag-inline=0 -fdiag-vector=0 -fdiag-parallel=0" -DCMAKE_CXX_COMPILER_ID="NEC" -DHAVE_STD_REGEX=1 -DBENCHMARK_ENABLE_TESTING=off -DBENCHMARK_ENABLE_WERROR=off -DTHREADS_PREFER_PTHREAD_FLAG=off -DBENCHMARK_DOWNLOAD_DEPENDENCIES=on && \
	sed -i 's/\+m,r/\+m/g' include/benchmark/utils.h && \
	cmake --build build --config Release -j8

benchmark_kernel_seq.s: benchmark_kernel.cpp benchmark_kernel.hpp Makefile
	$(CXX) -S $< $(CXXFLAGS) $(BENCHFLAGS) -report-all -report-file=benchmark_kernel_seq.L -o $@
benchmark_kernel_par.s: benchmark_kernel.cpp benchmark_kernel.hpp Makefile
	$(CXX) -S $< $(CXXFLAGS) $(BENCHFLAGS) -mparallel -report-all -report-file=benchmark_kernel_par.L -o $@
benchmark_kernel_omp.s: benchmark_kernel.cpp benchmark_kernel.hpp Makefile
	$(CXX) -S $< $(CXXFLAGS) $(BENCHFLAGS) -fopenmp -report-all -report-file=benchmark_kernel_omp.L -o $@

benchmark_kernel_seq.o: benchmark_kernel_seq.s
	$(CXX) -c $< $(CXXFLAGS) -o $@
benchmark_kernel_par.o: benchmark_kernel_par.s
	$(CXX) -c $< $(CXXFLAGS) -o $@
benchmark_kernel_omp.o: benchmark_kernel_omp.s
	$(CXX) -c $< $(CXXFLAGS) -o $@

bench_seq: benchmark.cpp benchmark_kernel_seq.o build_dependencies
	$(CXX) $< benchmark_kernel_seq.o $(CXXFLAGS) $(BENCHFLAGS) -Ibenchmark/include -Lbenchmark/build/src -lbenchmark -o $@
bench_par: benchmark.cpp benchmark_kernel_par.o build_dependencies
	$(CXX) $< benchmark_kernel_par.o $(CXXFLAGS) $(BENCHFLAGS) -mparallel -Ibenchmark/include -Lbenchmark/build/src -lbenchmark -o $@
bench_omp: benchmark.cpp benchmark_kernel_omp.o build_dependencies
	$(CXX) $< benchmark_kernel_omp.o $(CXXFLAGS) $(BENCHFLAGS) -fopenmp -Ibenchmark/include -Lbenchmark/build/src -lbenchmark -o $@
