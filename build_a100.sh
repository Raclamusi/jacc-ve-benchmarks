#!/bin/bash -e

STREAM_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$(which nvcc) -DCUDA_ARCH=sm_80 -DMODEL=cuda"
BUDE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$(which nvcc) -DCUDA_ARCH=sm_80 -DMODEL=cuda"
NBODY_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=$(which nvcc) -DCMAKE_C_COMPILER=$(which gcc) -DCMAKE_CXX_COMPILER=$(which g++) -DBENCHMARK_MODE=ON -DCALCULATE_POTENTIAL=OFF -DUSE_CUDA=ON -DRELAX_RSQRT_ACCURACY=ON -DTARGET_GPU=NVIDIA_CC80"

pushd BabelStream
rm -rf build
cmake -S . -B build $STREAM_FLAGS
cmake --build build
popd

pushd miniBUDE
rm -rf build
cmake -S . -B build $BUDE_FLAGS
cmake --build build
popd

pushd nbody
rm -rf build build_fp64
cmake -S . -B build $NBODY_FLAGS -DFP_L=32 -DFP_M=32
cmake --build build --parallel 4
cmake -S . -B build_fp64 $NBODY_FLAGS -DFP_L=64 -DFP_M=64
cmake --build build_fp64 --parallel 4
popd
