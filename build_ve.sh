#!/bin/bash -e

VE_ARCH="$(/opt/nec/ve/share/cmake/get_ve_arch.sh)"
FLAGS=(
  "-DCMAKE_TOOLCHAIN_FILE=/opt/nec/ve/share/cmake/toolchainVE.cmake"
  "-DARCH=${VE_ARCH:-ve}"
  "-DCMAKE_BUILD_TYPE=Release"
  "-DMODEL=omp"
  "-DRELEASE_FLAGS=-O4;-finline-functions;-report-all;-fdiag-inline=0;-fdiag-vector=0;-fdiag-parallel=0"
  "-DCMAKE_LINKER=$(which nld)"
  "-DOMP_FLAGS=-fopenmp"
  "-DOMP_LINK_FLAGS=-fopenmp"
)

pushd BabelStream
rm -rf build_ve
cmake -S . -B build_ve "${FLAGS[@]}" -DCXX_EXTRA_FLAGS="-std=c++20"
cmake --build build_ve --parallel 2
popd

pushd miniBUDE
rm -rf build_ve
cmake -S . -B build_ve "${FLAGS[@]}" -DCXX_EXTRA_FLAGS="-std=c++17" -DPPWI=1024
cmake --build build_ve --parallel 2
popd

pushd nbody-ve
make
popd
