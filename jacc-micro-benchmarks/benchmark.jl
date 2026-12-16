# Reference: https://github.com/pedrovalerolara/JACC-Test-Codes/blob/2231bb261c4c8fbb45e061327646352c9844a628/src/JACCTestCodes.jl

ENV["JULIA_VE_CONTEXT_MODE"] = "SCALAR"
using JACC
JACC.@init_backend

using BenchmarkTools
using Base.Cartesian

const JACC_BACKEND = Symbol(lowercase(string(JACC.backend)))
println("JACC backend: $JACC_BACKEND")

@static if JACC_BACKEND === :cuda
    import CUDA
    import CUDA: @device_code_warntype, @device_code_llvm, @device_code_ptx
    CUDA.versioninfo()
    println("device: $(CUDA.name(CUDA.device()))")
    macro device_code_native(expr)
        :(@device_code_ptx $(esc(expr)))
    end
elseif JACC_BACKEND === :amdgpu
    import AMDGPU
    import AMDGPU: @device_code_warntype, @device_code_llvm, @device_code_gcn
    AMDGPU.versioninfo()
    println("device: $(AMDGPU.HIP.name(AMDGPU.device()))")
    macro device_code_native(expr)
        :(@device_code_gcn $(esc(expr)))
    end
elseif JACC_BACKEND === :vectorengine
    import JACC.VectorEngineImpl: _nstreams
    import VectorEngine: @device_code_warntype, @device_code_llvm, @device_code_native
    println("Number of VE streams: ", _nstreams())
else
    macro device_code_warntype(expr) end
    macro device_code_llvm(expr) end
    macro device_code_native(expr) end
end

function run_benchmarks(only=nothing)
    if only === nothing || only == :empty_1d_for
        benchmark_empty_1d_for()
    end
    if only === nothing || only == :empty_1d_reduce
        benchmark_empty_1d_reduce()
    end
    if only === nothing || only == :empty_2d_for
        benchmark_empty_2d_for()
    end
    if only === nothing || only == :empty_2d_reduce
        benchmark_empty_2d_reduce()
    end
    SIZE = 100_000_000
    alpha = 2.0
    if only === nothing || only == :axpy_1d
        benchmark_1d_axpy(alpha, SIZE)
    end
    SIZE = 100_000_000
    if only === nothing || only == :dot_1d
        benchmark_1d_dot(SIZE)
    end
    SIZE = 10_000
    if only === nothing || only == :axpy_2d
        benchmark_2d_axpy(alpha, SIZE)
    end
    SIZE = 10_000
    if only === nothing || only == :dot_2d
        benchmark_2d_dot(SIZE)
    end
    SIZE = 10_000
    if only === nothing || only == :lbm
        benchmark_lbm(SIZE)
    end
end

function axpy_jacc(i, alpha, x, y)
    @inbounds y[i] += alpha * x[i]
end

function dot_jacc(i, x, y)
    return @inbounds x[i] * y[i]
end

function axpy_jacc(i, j, alpha, x, y)
    @inbounds y[i,j] += alpha * x[i,j]
end

function dot_jacc(i, j, x, y)
    return @inbounds x[i,j] * y[i,j]
end

function lbm_jacc(x, y, f1, f2, t, N)
    w_1 = 4.0/9.0
    w_2 = 1.0/9.0
    w_6 = 1.0/36.0

    @inbounds if 1 < x < N && 1 < y < N
        ym1 = y - 1
        i_1 = 0*N*N +  ym1   *N + x
        i_2 = 1*N*N +  ym1   *N + x-1
        i_3 = 2*N*N + (ym1-1)*N + x
        i_4 = 3*N*N +  ym1   *N + x+1
        i_5 = 4*N*N + (ym1+1)*N + x
        i_6 = 5*N*N + (ym1-1)*N + x-1
        i_7 = 6*N*N + (ym1-1)*N + x+1
        i_8 = 7*N*N + (ym1+1)*N + x+1
        i_9 = 8*N*N + (ym1+1)*N + x-1

        @nexprs 9 k -> t_k = f1[i_k]

        p = t_1 + t_2 + t_3 + t_4 + t_5 + t_6 + t_7 + t_8 + t_9
        u = ((t_2 + t_6 + t_9) - (t_4 + t_7 + t_8)) / p
        v = ((t_3 + t_6 + t_7) - (t_5 + t_8 + t_9)) / p

        base  = 1.0 - 1.5 * (u*u + v*v)

        feq_1 = w_1 * p * base

        feq_2 = w_2 * p * (base + 3.0*u + 4.5*u*u)
        feq_4 = w_2 * p * (base - 3.0*u + 4.5*u*u)

        feq_3 = w_2 * p * (base + 3.0*v + 4.5*v*v)
        feq_5 = w_2 * p * (base - 3.0*v + 4.5*v*v)

        upv = u + v
        feq_6 = w_6 * p * (base + 3.0*upv + 4.5*upv*upv)
        feq_8 = w_6 * p * (base - 3.0*upv + 4.5*upv*upv)

        vmu = v - u
        feq_7 = w_6 * p * (base + 3.0*vmu + 4.5*vmu*vmu)
        feq_9 = w_6 * p * (base - 3.0*vmu + 4.5*vmu*vmu)

        invt = 1.0 / t
        omt  = 1.0 - invt
        @nexprs 9 k -> f2[i_k] = t_k * omt + feq_k * invt
    end
end

function benchmark_empty_1d_for()
    println("empty 1d for")
    @btime begin
        JACC.parallel_for(10, $(i -> nothing))
    end
end

function benchmark_empty_1d_reduce()
    println("empty 1d reduce")
    @btime begin
        JACC.parallel_reduce(10, $(i -> 0.0))
    end
end

function benchmark_empty_2d_for()
    println("empty 2d for")
    @btime begin
        JACC.parallel_for((10, 10), $((i, j) -> nothing))
    end
end

function benchmark_empty_2d_reduce()
    println("empty 2d reduce")
    @btime begin
        JACC.parallel_reduce((10, 10), $((i, j) -> 0.0))
    end
end

function benchmark_1d_axpy(alpha, SIZE)
    x = ones(SIZE)
    y = ones(SIZE)
    jx = JACC.array(x)
    jy = JACC.array(y)
    for i in [100,1000,10000,100000,1000000,10000000,100000000]
        if i > SIZE
            break
        end
        println("axpy 1d jacc $i")
        @btime begin
            JACC.parallel_for($i, $axpy_jacc, $alpha, $jx, $jy)
        end
    end
end

function benchmark_1d_dot(SIZE)
    x = ones(SIZE)
    y = ones(SIZE)
    jx = JACC.array(x)
    jy = JACC.array(y)
    for i in [100,1000,10000,100000,1000000,10000000,100000000]
        if i > SIZE
            break
        end
        println("dot 1d jacc $i")
        @btime begin
            JACC.parallel_reduce($i, $dot_jacc, $jx, $jy)
        end
    end
end

function benchmark_2d_axpy(alpha, SIZE)
    x = ones(SIZE,SIZE)
    y = ones(SIZE,SIZE)
    jx = JACC.array(x)
    jy = JACC.array(y)
    for i in [10,32,100,316,1000,3162,10000]
        if i > SIZE
            break
        end
        println("axpy 2d jacc $i")
        @btime begin
            JACC.parallel_for(($i,$i), $axpy_jacc, $alpha, $jx, $jy)
        end
    end
end

function benchmark_2d_dot(SIZE)
    x = ones(SIZE,SIZE)
    y = ones(SIZE,SIZE)
    jx = JACC.array(x)
    jy = JACC.array(y)
    for i in [10,32,100,316,1000,3162,10000]
        if i > SIZE
            break
        end
        println("dot 2d jacc $i")
        @btime begin
            JACC.parallel_reduce(($i,$i), $dot_jacc, $jx, $jy)
        end
    end
end

function benchmark_lbm(SIZE)
    f1 = ones(SIZE * SIZE * 9) * 2.0
    f2 = ones(SIZE * SIZE * 9) * 3.0
    t  = 1.0
    jf1 = JACC.array(f1)
    jf2 = JACC.array(f2)
    for i in [10,32,100,316,1000,3162,10000]
        if i > SIZE
            break
        end
        println("lbm jacc $i")
        @btime begin
            JACC.parallel_for(($i,$i), $lbm_jacc, $jf1, $jf2, $t, $i)
        end
    end
end



println("========== axpy 1d ==========")
@device_code_warntype JACC.parallel_for(1, axpy_jacc, 1.0, JACC.ones(1), JACC.ones(1))
@device_code_llvm JACC.parallel_for(1, axpy_jacc, 1.0, JACC.ones(1), JACC.ones(1))
@device_code_native JACC.parallel_for(1, axpy_jacc, 1.0, JACC.ones(1), JACC.ones(1))
println("========== dot 1d ==========")
@device_code_warntype JACC.parallel_reduce(1, dot_jacc, JACC.ones(1), JACC.ones(1))
@device_code_llvm JACC.parallel_reduce(1, dot_jacc, JACC.ones(1), JACC.ones(1))
@device_code_native JACC.parallel_reduce(1, dot_jacc, JACC.ones(1), JACC.ones(1))
println("========== axpy 2d ==========")
@device_code_warntype JACC.parallel_for((1,1), axpy_jacc, 1.0, JACC.ones(1,1), JACC.ones(1,1))
@device_code_llvm JACC.parallel_for((1,1), axpy_jacc, 1.0, JACC.ones(1,1), JACC.ones(1,1))
@device_code_native JACC.parallel_for((1,1), axpy_jacc, 1.0, JACC.ones(1,1), JACC.ones(1,1))
println("========== dot 2d ==========")
@device_code_warntype JACC.parallel_reduce((1,1), dot_jacc, JACC.ones(1,1), JACC.ones(1,1))
@device_code_llvm JACC.parallel_reduce((1,1), dot_jacc, JACC.ones(1,1), JACC.ones(1,1))
@device_code_native JACC.parallel_reduce((1,1), dot_jacc, JACC.ones(1,1), JACC.ones(1,1))
println("========== lbm ==========")
@device_code_warntype JACC.parallel_for((1,1), lbm_jacc, JACC.ones(9), JACC.ones(9), 1.0, 1)
@device_code_llvm JACC.parallel_for((1,1), lbm_jacc, JACC.ones(9), JACC.ones(9), 1.0, 1)
@device_code_native JACC.parallel_for((1,1), lbm_jacc, JACC.ones(9), JACC.ones(9), 1.0, 1)

println("========== benchmark ==========")
run_benchmarks()
println("========== end ==========")
