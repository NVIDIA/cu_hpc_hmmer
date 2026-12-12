/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef CUDA_HELPERS_CUH_
#define CUDA_HELPERS_CUH_

#include <cuda/std/limits>
#include <cuda/std/type_traits>

#define WARP_SIZE (32)
#define FULL_MASK (0xFFFFFFFFu)

#define MAX_WARPS_PER_BLOCK (32)

#ifndef DIV_UP
#define DIV_UP(a,b) (((a)+((b)-1))/(b))
#endif

#ifndef MIN
#define MIN(x,y) (((x)<(y))?(x):(y))
#endif

#ifndef NEXT_MULT
#define NEXT_MULT(x, m) (DIV_UP((x),(m))*(m))
#endif

#ifndef GUMBEL_SMALLX1
#define GUMBEL_SMALLX1 (5E-9)
#endif

// 2xALU (.u8x4, .s8x4 and .s16x2 packed ops), on family-specific targets only:
//   family 12, sm_120f and above: CUDA >= 13.2
//   family 10, sm_107f and above: CUDA >= 13.4
#define CUDA_TOOLKIT_VER (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__)

#if defined(__CUDA_ARCH__) && defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && \
    ((__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1200 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1300 && CUDA_TOOLKIT_VER >= 1302) || \
     (__CUDA_ARCH_FAMILY_SPECIFIC__ >= 1070 && __CUDA_ARCH_FAMILY_SPECIFIC__ < 1100 && CUDA_TOOLKIT_VER >= 1304))

#define USE_2XALU_INSTRUCTIONS

#endif

// used in cuMSV.cu, cuBias.cu and cuVit.cu
static __device__ __forceinline__ double esl_gumbel_surv_d(double x, double mu, double lambda) {

        double y  = lambda*(x-mu);
        double ey = -exp(-y);

        return (fabs(ey) < GUMBEL_SMALLX1) ? -ey : 1.0 - exp(ey);
}

__device__ constexpr bool is_valid_bdim(int size) {

        if (size ==         0) {  return true; }
        if (size  < WARP_SIZE) {  return (size & (size - 1)) == 0; }
        return (size % WARP_SIZE) == 0;
}

template<int VLEN,
         typename VAL_T>
struct __align__(sizeof(VAL_T)*VLEN) vector_t {

        using VALUE_T = VAL_T;
        static constexpr int NELEM = VLEN;

        static constexpr int TOTAL_SIZE = sizeof(VAL_T)*VLEN;

        static_assert(TOTAL_SIZE > 0 &&
                      0 == (TOTAL_SIZE & (TOTAL_SIZE-1)));

        static_assert(TOTAL_SIZE <= 32);

        VAL_T u[VLEN];

        __device__ vector_t() {}
        __device__ vector_t(VAL_T init) {
                #pragma unroll
                for(int i = 0; i < VLEN; i++) {
                        u[i] = init;
                }
        }
};

template<typename T>
struct is_vector_t : ::cuda::std::false_type {};

template<int VLEN,
         typename VAL_T>
struct is_vector_t<vector_t<VLEN, VAL_T>> : std::true_type {};


struct OP_ADD {
        static constexpr bool IS_PRIM = true;
        template<typename T>
        __device__ T operator()(T a, T b) const {
                return (a+b);
        }
};

struct OP_MIN {
        static constexpr bool IS_PRIM = true;
        template<typename T>
        __device__ T operator()(T a, T b) const {
                return min(a, b);
        }
};

struct OP_MAX {
        static constexpr bool IS_PRIM = true;
        template<typename T>
        __device__ T operator()(T a, T b) const {
                return max(a, b);
        }
};

struct OP_MAX_S16X2 {
        static constexpr bool IS_PRIM = false;
        template<typename T>
        __device__ T operator()(T a, T b) const {
                T ret;
#ifdef USE_2XALU_INSTRUCTIONS
                // fast path for hopper + blackwell variants (sm_90+)
                #pragma message("Using max.s16x2 ptx instruction in group reductions")
                asm ("max.s16x2 %0, %1, %2;" : "=r"(ret) : "r"(a), "r"(b));
#else
                ret = __vmaxs2(a, b);
#endif
                return ret;
        }
};

template <typename T>
struct false_trap : ::cuda::std::false_type {};

__device__ __forceinline__ unsigned int __laneid() {
        unsigned int ret;
        asm ("mov.u32 %0, %%laneid;" : "=r"(ret));
        return ret;
}


template<typename INT_T>
__host__ __device__ INT_T next_pow2(INT_T x) {

        static_assert(::cuda::std::is_integral<INT_T>::value,
                      "INT_T must be an unsigned integral type");

        using UINT_T = typename ::cuda::std::make_unsigned<INT_T>::type;
        UINT_T u = static_cast<UINT_T>(x);

        if (u == 0) {
                return INT_T(1);
        }

        u--;

        #pragma unroll
        for(int i = 1; i <= sizeof(u)*8 / 2; i *= 2) {
                u |= u >> i;
        }

        return static_cast<INT_T>(u+1);
}

// compute the (sub)warp mask of the calling thread; if GROUP_SIZE=0 then the
// mask is computed according to the x size of the block; if GROUP_SIZE >
// WARP_SIZE returns a full mask.
template<int GROUP_SIZE>
__device__ unsigned int get_mask() {

        static_assert(0 == (GROUP_SIZE & (GROUP_SIZE - 1)));
        
        unsigned int mask = FULL_MASK;
#if 0
        if constexpr(GROUP_SIZE && GROUP_SIZE < WARP_SIZE) {
                mask = ((1ull << GROUP_SIZE)-1) << (__laneid() & ~(GROUP_SIZE-1));
        }
#else
        if constexpr(GROUP_SIZE == 0) { 
                if (blockDim.x < WARP_SIZE) {
                        mask = ((1ull << blockDim.x)-1) << (__laneid() & ~(blockDim.x-1));
                }
        } else if constexpr(GROUP_SIZE  < WARP_SIZE) {
                mask = ((1ull << GROUP_SIZE)-1) << (__laneid() & ~(GROUP_SIZE-1));
        }
#endif
        return mask;
}

// synchronizes the calling thread with the group it belongs to; if GROUP_SIZE
// = 0 the size of the synchronization is computed at run-time according to
// blockDim.x; if GROUP_SIZE > WARP_SIZE then it is assumed that the group is
// the whole block.
template<int GROUP_SIZE = 0>
__device__ void __group_sync() {

        if constexpr(GROUP_SIZE == 0) {
                if (blockDim.x > WARP_SIZE) { __syncthreads(); }
                else                        { __syncwarp(get_mask<GROUP_SIZE>()); }
        }
        else if constexpr(GROUP_SIZE > WARP_SIZE) { __syncthreads(); }
        else                                      { __syncwarp(get_mask<GROUP_SIZE>()); }

        return;
}

// returns 1 if "pred" evaluates to true for at least one thread in the group;
// if GROUP_SIZE = 0 the size of the operation is computed at run-time
// according to blockDim.x; if GROUP_SIZE > WARP_SIZE then it is assumed that
// the group is the whole block.
template<int GROUP_SIZE>
__device__ int __group_any(int pred) {

        int ret;
        
        if constexpr(GROUP_SIZE == 0) {
                if (blockDim.x > WARP_SIZE) { ret = __syncthreads_or(pred); }
                else                        { ret = __any_sync(get_mask<GROUP_SIZE>(), pred); }
        }
        else if constexpr(GROUP_SIZE > WARP_SIZE) { ret = __syncthreads_or(pred); }
        else                                      { ret = __any_sync(get_mask<GROUP_SIZE>(), pred); }

        return ret;
}


// group reductions

// performs a reduction with operator OP_T across the (sub)warp of size WSIZE;
// if WSIZE = 0 the size of the subwarp is computed at run-time according to
// min(blockDim.x, WARP_SIZE); the subwarp size must be a power of two; if
// WSIZE > WARP_SIZE then WARP_SIZE is used.
template<int WSIZE, // (sub)warp size
         typename OP_T,
         typename VAL_T>
__device__ VAL_T __warp_reduce(VAL_T val) {

        static_assert(WSIZE <= WARP_SIZE);
        static_assert(0 == (WSIZE & (WSIZE-1)));

        const unsigned int mask = get_mask<WSIZE>();

        if constexpr((::cuda::std::is_same<VAL_T,          int>::value ||
                      ::cuda::std::is_same<VAL_T, unsigned int>::value) &&
                      OP_T::IS_PRIM) {

                if      constexpr(::cuda::std::is_same<OP_T, OP_MAX>::value) { val = __reduce_max_sync(mask, val); } 
                else if constexpr(::cuda::std::is_same<OP_T, OP_MIN>::value) { val = __reduce_min_sync(mask, val); }
                else if constexpr(::cuda::std::is_same<OP_T, OP_ADD>::value) { val = __reduce_add_sync(mask, val); }
                else {
                        static_assert(false_trap<OP_T>::value, "Unsupported reduction operation for 32-bit integers!");
                }
        } else {
                 if constexpr(WSIZE == 0) {
                        int wsize = min(blockDim.x, WARP_SIZE);
                        for(int i = wsize/2; i; i /= 2) {
                                val = OP_T()(val, __shfl_xor_sync(mask, val, i, WARP_SIZE));
                        }
                } else {
                        #pragma unroll
                        for(int i = WSIZE/2; i; i /= 2) {
                                val = OP_T()(val, __shfl_xor_sync(mask, val, i, WSIZE));
                        }
                }
        }
        return val;
}

template<int BDIM_X = 0,
         typename OP_T,
         typename VAL_T>
__device__ VAL_T __group_op(VAL_T val, const VAL_T neut_val) {

        static_assert(is_valid_bdim(BDIM_X));

        constexpr int SHMEM_SIZE = (BDIM_X == 0) ? MAX_WARPS_PER_BLOCK:
                                                   DIV_UP(BDIM_X, WARP_SIZE);

        // if BDIM_X > WARP_SIZE then warp reductions
        // are done at WARP SIZE; otherwise at BDIM_X
        constexpr int WRED_SIZE = MIN(BDIM_X, WARP_SIZE);

        val = __warp_reduce<WRED_SIZE, OP_T>(val);

        // if BDIM_X <= WARP_SIZE:  SHMEM_SIZE = 0 or 1
        // else:                    SHMEM_SIZE = BDIM_X / WARP_SIZE
        if constexpr(SHMEM_SIZE <= 1) {
                return val;
        }

        // early exit if BDIM_X=0 but still <= 32 threads along x dim
        const int nwarp = (BDIM_X > 0) ? SHMEM_SIZE : DIV_UP(blockDim.x, WARP_SIZE);
        if (nwarp <= 1) {
                return val;
        }
        
        // BDIM_X/blockDim.x > WARP_SIZE, perfrom intra-warp reductions via shmem
        const int lid = threadIdx.x % WARP_SIZE;
        const int wid = threadIdx.x / WARP_SIZE;

        __shared__ VAL_T sh[SHMEM_SIZE];

        if (lid == 0) {
                sh[wid] = val;
        }
        __syncthreads();

        // all warps reduce (avoid additional syncs)
        val = (lid < nwarp) ? sh[lid] : neut_val;
        __syncthreads();

        val = __warp_reduce<WRED_SIZE, OP_T>(val);

        return val;
}

template<int BDIM_X = 0,
         typename VAL_T>
__device__ VAL_T __group_min(VAL_T val) {

        constexpr VAL_T MAX_VAL = ::cuda::std::numeric_limits<VAL_T>::highest();
        return  __group_op<BDIM_X, OP_MIN>(val, MAX_VAL);
}

template<int BDIM_X = 0,
         typename VAL_T>
__device__ VAL_T __group_max(VAL_T val) {
        
        constexpr VAL_T MIN_VAL = ::cuda::std::numeric_limits<VAL_T>::lowest();
        return  __group_op<BDIM_X, OP_MAX>(val, MIN_VAL);
}

template<int BDIM_X = 0,
         typename VAL_T>
__device__ VAL_T __group_max_s16x2(VAL_T val) {
        
        constexpr VAL_T MIN_VAL = ::cuda::std::numeric_limits<VAL_T>::lowest();
        return  __group_op<BDIM_X, OP_MAX_S16X2>(val, MIN_VAL);
}

template<int BDIM_X = 0,
         typename VAL_T>
__device__ VAL_T __group_add(VAL_T val) {

        constexpr VAL_T ZERO_VAL = VAL_T(0);
        return  __group_op<BDIM_X, OP_ADD>(val, ZERO_VAL);
}

// multiple-arguments shuffle up/down functions

template<int BDIM_X,
        auto VALUE_IN,
        typename VAL_T,
        typename... REST_T>
__device__ void __group_shfl_up(VAL_T &first, REST_T&... rest) {

        static_assert(is_valid_bdim(BDIM_X));
        static_assert((::cuda::std::is_same<VAL_T, REST_T>::value && ...));

        constexpr int N = 1 + sizeof...(REST_T);

        if constexpr(BDIM_X <= WARP_SIZE) {
                const unsigned int mask = get_mask<BDIM_X>();

                first = __shfl_up_sync(mask, first, 1, BDIM_X);
                ((rest = __shfl_up_sync(mask, rest, 1, BDIM_X)), ...);

                if ((__laneid() & (BDIM_X-1)) == 0) {
                        first = VAL_T(VALUE_IN);
                        ((rest = VAL_T(VALUE_IN)), ...);
                }
        } else {
                const int tid = threadIdx.x;
                const int lid = tid % WARP_SIZE;
                const int wid = tid / WARP_SIZE;

                constexpr int NWARP = BDIM_X / WARP_SIZE;
                __shared__ VAL_T sh[N][NWARP];

                if (lid == WARP_SIZE-1) {
                        int k = 0;
                        sh[k++][wid] = first;
                        ((sh[k++][wid] = rest), ...);
                }
                __syncthreads();

                first = __shfl_up_sync(FULL_MASK, first, 1);
                ((rest = __shfl_up_sync(FULL_MASK, rest, 1)), ...);

                if (!lid) {
                        int k = 0;
                        first = wid ? sh[k++][wid-1] : VAL_T(VALUE_IN);
                        ((rest = wid ? sh[k++][wid-1] : VAL_T(VALUE_IN)), ...);
                }
                __syncthreads();
        }
}

template<int BDIM_X,
        auto VALUE_IN,
        typename VAL_T,
        typename... REST_T>
__device__ __forceinline__ void __group_shfl_down(VAL_T &first, REST_T&... rest) {

        static_assert(is_valid_bdim(BDIM_X));
        static_assert((::cuda::std::is_same<VAL_T, REST_T>::value && ...),
                        "All arguments must be of the same type.");

        constexpr int N = 1 + sizeof...(REST_T);

        if constexpr(BDIM_X <= WARP_SIZE) {
                const unsigned int mask = get_mask<BDIM_X>();

                first = __shfl_down_sync(mask, first, 1, BDIM_X);
                ((rest = __shfl_down_sync(mask, rest, 1, BDIM_X)), ...);

                if ((__laneid() & (BDIM_X-1)) == BDIM_X-1) {
                        first = VAL_T(VALUE_IN);
                        ((rest = VAL_T(VALUE_IN)), ...);
                }
        } else {
                const int tid = threadIdx.x;
                const int lid = tid % WARP_SIZE;
                const int wid = tid / WARP_SIZE;

                constexpr int NWARP = BDIM_X / WARP_SIZE;
                __shared__ VAL_T sh[N][NWARP];

                if (lid == 0) {
                        int k = 0;
                        sh[k++][wid] = first;
                        ((sh[k++][wid] = rest), ...);
                }
                __syncthreads();

                first = __shfl_down_sync(FULL_MASK, first, 1);
                ((rest = __shfl_down_sync(FULL_MASK, rest, 1)), ...);

                if (lid == WARP_SIZE-1) {
                        int k = 0;
                        first = (wid < NWARP-1) ? sh[k++][wid+1] : VAL_T(VALUE_IN);
                        ((rest = (wid < NWARP-1) ? sh[k++][wid+1] : VAL_T(VALUE_IN)), ...);
                }
                __syncthreads();
        }
}


// vector roll up function, only used in MSV

// returns:
// * v[    tid-1], if tid  > 0 && < roll_sz
// * v[roll_sz-1], if tid == 0
// * undefiend     if tid >= roll_sz
//
// roll_sz must be < BDIM_X
template<int BDIM_X,
         typename VEC_T>
__device__ VEC_T __group_roll_up(int roll_sz, const VEC_T v) {

        static_assert(is_vector_t<VEC_T>::value);

        static_assert(BDIM_X > 0 &&
                      ( ((BDIM_X & (BDIM_X-1)) == 0) ||
                        ((BDIM_X %  WARP_SIZE) == 0)));
        VEC_T ret;

        if constexpr(BDIM_X <= WARP_SIZE) {

                const unsigned int mask = get_mask<BDIM_X>();

                const int lid = __laneid() & (BDIM_X-1);
                const int src = lid ? lid-1 : roll_sz-1;

                #pragma unroll
                for(int i = 0; i < VEC_T::NELEM; i++) {
                        ret.u[i] = __shfl_sync(mask, v.u[i], src, BDIM_X);
                }
        } else {
                const int tid = threadIdx.x;
                const int lid = tid % WARP_SIZE;
                const int wid = tid / WARP_SIZE;

                constexpr int NWARP = BDIM_X/WARP_SIZE;

                __shared__ VEC_T sh[NWARP];

                const int last_th = roll_sz-1;

                if ((tid < last_th && lid == WARP_SIZE-1) || tid == last_th) {
                        sh[wid] = v;
                }
                __syncthreads();

                #pragma unroll
                for(int i = 0; i < VEC_T::NELEM; i++) {
                        ret.u[i] = __shfl_up_sync(FULL_MASK, v.u[i], 1);
                }

                if (!lid) {
                        ret = wid ? sh[wid-1] : sh[last_th/WARP_SIZE];
                }
                __syncthreads();
        }
        return ret;
}

#endif
