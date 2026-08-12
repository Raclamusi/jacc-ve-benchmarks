# Benchmarks for Evaluating the JACC.jl VectorEngine Backend

## Get source codes

```sh
git clone https://github.com/Raclamusi/jacc-ve-benchmarks.git
cd jacc-ve-benchmarks
git clone https://github.com/Raclamusi/jacc-nbody.git
git clone --recurse-submodules https://github.com/ymiki-repo/nbody.git
git clone --recurse-submodules --branch hip-amdgpu https://github.com/keichi/nbody.git nbody-amdgpu
git clone https://github.com/Raclamusi/JACC-applications.git
git clone https://github.com/UoB-HPC/BabelStream.git
git clone https://github.com/UoB-HPC/miniBUDE.git
```

## Requirements
### VectorEngine.jl
Clone https://github.com/Raclamusi/VectorEngine.jl and build its dependencies (such as a custom version of Julia built with LLVM-VE) according to the README.

### JACC.jl for Vector Engine
Clone https://github.com/Raclamusi/JACC.jl/tree/ve_hardcoding .

### Original JACC.jl
The original Julia and JACC.jl are also required to run on CPUs or GPUs.

If Julia is not installed on your system, you can install it using [juliaup](https://github.com/JuliaLang/juliaup).

```sh
curl -fsSL https://install.julialang.org | sh
```

Install JACC.jl and the package for your chosen backend (such as CUDA.jl or AMDGPU.jl) using the Julia package manager.

```julia
$ julia
julia> ]
pkg> add JACC
pkg> add CUDA
pkg> # press Ctrl+D to exit
```
