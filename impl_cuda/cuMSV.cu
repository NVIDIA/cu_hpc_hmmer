/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
//#include <thrust/sort.h>

#include "cudamacro.h"
#include "global.h"
#include "oprofile.h"

#include "cuFilter.h"
#include "cuMSV.h"

#include "cuda_helpers.cuh"

#define SSV_SUCCESS      (0)
#define SSV_ERR_RANGE    (1)
#define SSV_ERR_NORESULT (2)

#define NTHREAD   (64)

// only used with MSV
#define MIN_BLK_X   (1) // with 256 threads per sequence and 32-bytes vectors
#define MAX_BLK_X (256) // we can reach maximum model size of 8192            
                         
#define MIN_VSIZE  (4) // min/max vector size, in bytes, of the SSV/MSV
#define MAX_VSIZE (32) // model matrices processed by a single thread

typedef struct {
        float scale;
        unsigned char bias;
        unsigned char base;
        unsigned char tbm;
        unsigned char tec;
} ssvmsv_param_t;

__device__ __forceinline__ unsigned char unbiased_byteify_d(float scale, float val) {

        val  = -1.0f*roundf(scale*val);
        return (val > 255.0f) ? 255 : (unsigned char)val;
}

#if 0
template<int VSIZE, typename T>
__device__ void vprint_d(const char *name, T *a) {

        printf("%s:", name);
        for(int i = 0; i < VSIZE; i++) {
                printf(" %3d", a[i]);
        }
        printf("\n");

        return;
}
#endif

__device__ __forceinline__ unsigned int max_u8x4(unsigned int a, unsigned int b) {
        
        unsigned int result = 0;
#ifdef USE_2XALU_INSTRUCTIONS
        // fast path for blackwell (sm_120f+) and rubin variants
        #pragma message("Using max.u8x4 ptx instruction for SSV/MSV kernel")
        asm ("max.u8x4 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
#else
        // fallback for other architectures
        result = __vmaxu4(a, b);
#endif  
        return result;
}       
        
__device__ __forceinline__ unsigned int add_sat_u8x4(unsigned int a, unsigned int b) {

        unsigned int result = 0;
#ifdef USE_2XALU_INSTRUCTIONS
        // fast path for blackwell (sm_120f+) and rubin variants
        #pragma message("Using add.sat.u8x4 ptx instruction for SSV/MSV kernel")
        asm("add.sat.u8x4 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
#else
        // fallback for other architectures
        result = __vaddus4(a, b);
#endif
        return result;
}

__device__ __forceinline__ unsigned int sub_sat_s8x4(unsigned int a, unsigned int b) {

        unsigned int result = 0;
#ifdef USE_2XALU_INSTRUCTIONS
        // fast path for blackwell (sm_120f+) and rubin variants
        #pragma message("Using sub.sat.s8x4 ptx instruction for SSV/MSV kernel")
        asm("sub.sat.s8x4 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
#else
        // fallback for other architectures
        result = __vsubss4(a, b);
#endif
        return result;
}

__device__ __forceinline__ unsigned int sub_sat_u8x4(unsigned int a, unsigned int b) {

        unsigned int result = 0;
#ifdef USE_2XALU_INSTRUCTIONS
        // fast path for blackwell (sm_120f+) and rubin variants
        #pragma message("Using sub.sat.u8x4 ptx instruction for SSV/MSV kernel")
        asm("sub.sat.u8x4 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
#else
        // fallback for other architectures
        result = __vsubus4(a, b);
#endif
        return result;
}

__device__ __forceinline__ unsigned char hmax(unsigned int pack) {

        unsigned int m1 = max_u8x4(pack, pack >> 16);
        unsigned int m2 = max_u8x4(  m1,   m1 >>  8);

        return (unsigned char)m2;
}

// alters parameter's content
template<typename VEC_T>
__device__ void vec_red_max_u8x4(VEC_T &vec) {

        static_assert(0 == (VEC_T::NELEM & (VEC_T::NELEM-1)));
#if 0
        #pragma unroll
        for(int l = 1; l < VEC_T::NELEM; l++) {
                vec.u[0] = max_u8x4(vec.u[0], vec.u[l]);
        }
#else
        #pragma unroll
        for(int l = 1; l < VEC_T::NELEM; l *= 2) {
                #pragma unroll
                for(int m = 0; m < VEC_T::NELEM; m += 2*l) {
                        vec.u[m] = max_u8x4(vec.u[m], vec.u[m+l]);
                }
        }
#endif
        return;
}

// treats the filtering of nseq sequences and
// model of size Q as a single problem of size
// sum_{k=0,nseq-1}(length(seq[i])*Q
template<int VSIZE> // no. of bytes per thread
__global__
__launch_bounds__(NTHREAD)
void SSV_k(const __grid_constant__ ssvmsv_param_t p,
           const int Q,
           const unsigned char *__restrict__ sbv,
           const long long nseq,
           const long long *__restrict__ seqOffs,
           const unsigned char *__restrict__ seqData,
                 unsigned int *__restrict__ partialMax) {
        
        static_assert(0 == (VSIZE & (VSIZE-1)));
        static_assert((VSIZE % sizeof(unsigned int)) == 0);

        constexpr int VEC_LEN = VSIZE/sizeof(unsigned int);
        using vec_t = vector_t<VEC_LEN, unsigned int>;

        constexpr unsigned int M128 = 0x80808080u;

        const long long tid = ((long long)blockIdx.x)*blockDim.x + threadIdx.x;
        const long long colTot = nseq*Q;

        if (tid >= colTot) {
                return;
        }

        const long long seq = tid / Q;
        const int       col = tid - seq*Q; // tid%Q

        const int seqLen = seqOffs[seq+1]-seqOffs[seq];

        const unsigned char tjb = unbiased_byteify_d(p.scale, logf(3.0f / float(seqLen+3)));
        if (tjb + p.tbm + p.tec + p.bias >= 127) {
                // the optimizations are not guaranteed
                // to work under these conditions
                //
                // don't do anything for this sequence,
                // SSV_finalize_k() will compute the same
                // check and the sequence will be passed
                // to MSV
                return;
        }

        const unsigned char *__restrict__ seqPtr = seqData + seqOffs[seq];

        //unsigned int E = M128;
        vec_t E(M128);

        const vec_t *__restrict__ sbv_vec = reinterpret_cast<const vec_t *>(sbv);

        vec_t S(M128);

        int j = col;
        for(int i = 0; i < seqLen; i++) {

                j = (j == Q) ? 0 : j;

                const vec_t tmp = sbv_vec[seqPtr[i]*Q + j];

                #pragma unroll
                for(int l = 0; l < VEC_LEN; l++) {
                        S.u[l] = sub_sat_s8x4(S.u[l], tmp.u[l]);
                }

                #pragma unroll
                for(int l = 0; l < VEC_LEN; l++) {
                        E.u[l] = max_u8x4(E.u[l], S.u[l]);
                }

                if (j == Q-1) {
                        #pragma unroll
                        for(int l = VEC_LEN-1; l; l--) {
                                 S.u[l] = __funnelshift_l(S.u[l-1], S.u[l], 8);
                        }
                        S.u[0] <<= 8;

                        // is only S.u[0] sufficient?
                        #pragma unroll
                        for(int l = 0; l < VEC_LEN; l++) {
                                S.u[l] |= M128;
                        }
                }
                j++;
        }

        // vertical reduction
        vec_red_max_u8x4(E);

        // horizontal reduction
        unsigned int maxE = hmax(E.u[0]);

#if 1
        // this version performs (sub)warp aggregation
        // of max to reduce global atomics;

        const int lid = threadIdx.x % WARP_SIZE;

        unsigned int mask = __match_any_sync(FULL_MASK, seq);
        maxE = __reduce_max_sync(mask, maxE);

        if (lid == __ffs(mask)-1) {
                atomicMax(partialMax+seq, maxE);
        }
#else
        atomicMax(partialMax+seq, maxE);
#endif
        return;
}

__global__ void SSV_finalize_k(const __grid_constant__ ssvmsv_param_t p,
                               const long long nseq,
                               const long long *__restrict__ seqOffs,
                                     const unsigned int *__restrict__ partialMax,
                                     long long *__restrict__ failNum,
                                     long long *__restrict__ failInd,
                                     float *__restrict__ score) {

        const long long tid = ((long long)blockIdx.x)*blockDim.x + threadIdx.x;

        if (tid >= nseq) {
                return;
        }

        const int seqLen = seqOffs[tid+1]-seqOffs[tid];
        const unsigned char tjb = unbiased_byteify_d(p.scale, logf(3.0f / float(seqLen+3)));

        //if (!gid) printf("Max E: %3u\n", E.uc[0]);

        // for the case (xJ > base) below to make it 
        // equal to the cpu version (which doesn't specify
        // a value)
        float sc = 0; //-INFINITY;
        unsigned char rv = SSV_SUCCESS;

        unsigned int maxE = partialMax[tid];

        if (tjb + p.tbm + p.tec + p.bias >= 127) {
                rv = SSV_ERR_NORESULT;
        } else {
                if (maxE >= 255 - p.bias)  {
                        sc = INFINITY;
                        rv = (p.base - tjb - p.tbm < 128) ?  SSV_ERR_NORESULT : SSV_ERR_RANGE;
                } else {
                        maxE += p.base - tjb - p.tbm-128;
                        if (maxE >= 255 - p.bias) {
                                sc = INFINITY;
                                rv = SSV_ERR_RANGE;
                        } else {
                                unsigned short xJ = maxE - p.tec;
                                if (xJ > p.base) {
                                        rv = SSV_ERR_NORESULT;
                                } else {
                                        sc = (float(xJ - tjb) - float(p.base)) / p.scale - 3.0f;
                                }
                        }
                }
        }

        // this sequence must pass through MSV
        if (rv == SSV_ERR_NORESULT) {
                unsigned long long n = atomicAdd((unsigned long long *)failNum, 1);
                failInd[n] = tid;
        }

        //retv[tid] = rv;
        score[tid] = sc;

        return;
}

// version with template block sizes
template<int BDIM_X,
         int BDIM_Y,
         int VSIZE> // no. of bytes per thread, must be a multiple of four
__global__ 
__launch_bounds__(BDIM_X*BDIM_Y)
void MSV_k(const __grid_constant__ ssvmsv_param_t p,
           const int Q, // no. of vectors of size VSIZE per row of the model
           const unsigned char *__restrict__ rbv,
           const long long msvNum,
           const long long *__restrict__ seqIds,
           const long long *__restrict__ seqOffs,
           const unsigned char *__restrict__ seqData,
                 float *__restrict__ score) {
        
        static_assert(0 == (VSIZE & (VSIZE-1)));
        static_assert((VSIZE % sizeof(unsigned int)) == 0);

        constexpr int VEC_LEN = VSIZE/sizeof(unsigned int);
        using vec_t = vector_t<VEC_LEN, unsigned int>;

        const int tidx = threadIdx.x;
        const int tidy = threadIdx.y;

        const long long gid = (long long)blockIdx.x*BDIM_Y + tidy;

        if (gid >= msvNum) {
                //if (!tidx) printf("msvNum: %lld, blockIdx.x: %u, threadIdx.y: %u\n", msvNum, blockIdx.x, threadIdx.y);
                return;
        }
        const long long seqId = seqIds[gid];

        const int seqLen = seqOffs[seqId+1]-seqOffs[seqId];
        const unsigned char *__restrict__ seqPtr = seqData + seqOffs[seqId];

        const unsigned char tjb  = unbiased_byteify_d(p.scale, logf(3.0f / float(seqLen+3)));
        const unsigned char tjbm = tjb + p.tbm;

        unsigned char J = 0;

        //const unsigned int tecv  = __byte_perm(p.tec,  0, 0x0000);
        const unsigned int biasv = __byte_perm(p.bias, 0, 0x0000);

        // B = _mm_subs_epu8(basev, tjbmv) of the cpu version; in this offset-unsigned
        // encoding 0 is -infinity, so the subtraction must clamp (max(0,.)), not wrap
        unsigned int B = __byte_perm(max(0, (int)p.base - (int)tjbm), 0, 0x0000);


        vec_t M(0);

        const vec_t *__restrict__ rbv_vec = reinterpret_cast<const vec_t *>(rbv + tidx*VEC_LEN*sizeof(unsigned int));

        for(int i = 0; i < seqLen; i++) {

                vec_t m = __group_roll_up<BDIM_X>(Q, M);

                if (!tidx) {
                        #pragma unroll
                        for(int l = VEC_LEN-1; l; l--) {
                                m.u[l] = __funnelshift_l(m.u[l-1], m.u[l], 8);
                        }
                        m.u[0] <<= 8;
                }

                unsigned int locMax = 0;

                if (tidx < Q) {
                        vec_t E(0);

                        const vec_t tmp = rbv_vec[seqPtr[i]*Q];

                        #pragma unroll
                        for(int l = 0; l < VEC_LEN; l++) {
                                E.u[l] =     max_u8x4(m.u[l], B);
                                E.u[l] = add_sat_u8x4(E.u[l], biasv); 
                                E.u[l] = sub_sat_u8x4(E.u[l], tmp.u[l]);
                        }
                        M = E;

                        // compute max of E
                        vec_red_max_u8x4(E);   // vertical red
                        locMax = hmax(E.u[0]); // horizontal red
                }

                unsigned int maxE = __group_max<BDIM_X>(locMax);

                // check for overflow cond
                int ofl = maxE + p.bias;

                // update J and B; both subs saturate at 0 in the cpu version
                // (_mm_subs_epu8): on J the (int) casts stop maxE (unsigned) from
                // wrapping and J >= 0 gives the floor; on B the floor needs max(0,.)
                J = max((int)J, (int)maxE - (int)p.tec);
                B = __byte_perm(max(0, max((int)p.base, (int)J) - (int)tjbm), 0, 0x0000);

                if(ofl >= 255) {
                        if (!tidx) {
                                //printf("seq %d: OVERFLOW!!!\n", seqId);
                                score[seqId] = INFINITY;
                                //retv[seqId] = SSV_ERR_RANGE;
                        }
                        return;
                }
        }
        if (!tidx) {
                score[seqId] = (float(J - tjb) - float(p.base)) / p.scale - 3.0f;
                //retv[seqId] = SSV_SUCCESS;
        }
        return;
}

// this dispatcher calls the MSV_k kernel with the smallest power of two
// threads per sequence (blockDim.x) greater than or equal op->msvNVec, if
// op->msvNVec is <= WARP_SIZE; otherwise with a number of threads equal to the
// smallest multiple of WARP_SIZE greater than or equal op->msvNVec.
// The recursion is such that CURR_VSIZE runs faster than CURR_BLK_X so
// the first CURR_BLK_X >= op->msvNVec is used to launch the kernel.
template<int CURR_BLK_X,
         int CURR_VSIZE>
void dispatchMSV_kern(cuFilterCtx_t *ctx,
                      ssvmsv_param_t param,
                      long long *seqOff_d,
                      unsigned char *seqBuf_d,
                      oprofile_t *op,
                      cudaStream_t stream) {

        static_assert(CURR_BLK_X >= MIN_BLK_X && CURR_BLK_X <= MAX_BLK_X);
        static_assert(CURR_VSIZE >= MIN_VSIZE && CURR_VSIZE <= MAX_VSIZE);

        const int vsize = op->msvVSize; // vsize
        const int nth   = op->msvNVec;  // nth
#if 0
        printf("testing %s<%d, %d> with op->msvVSize: %d, op->msvNVec: %d\n",
                __func__, CURR_BLK_X, CURR_VSIZE, op->msvVSize, op->msvNVec);

#endif
        if (nth <= CURR_BLK_X && vsize == CURR_VSIZE) {

                constexpr int BX = CURR_BLK_X;
                constexpr int BY = (CURR_BLK_X <= WARP_SIZE) ? NTHREAD/CURR_BLK_X : 1;

                const dim3 block(BX, BY);
                const dim3 grid(DIV_UP(ctx->ssvFailNum_h[0], block.y));

                MSV_k<BX, BY, CURR_VSIZE>
                     <<<grid, block, 0, stream>>>(param, nth,
                                                       op->rbv_d,
                                                  ctx->ssvFailNum_h[0],
                                                  ctx->ssvFailInd_d,
                                                  seqOff_d, seqBuf_d, 
                                                  ctx->msvScore_d);
                CHECK_ERROR("MSV_k");
                return;
        }

        constexpr int NEXT_VSIZE = (CURR_VSIZE == MAX_VSIZE) ? MIN_VSIZE : CURR_VSIZE*2;
        // double CURR_BLK_X until reaching WARP_SIZE, then add WARP_SIZE
        constexpr int NEXT_BLK_X = (CURR_VSIZE == MAX_VSIZE) ?
                                        (CURR_BLK_X < WARP_SIZE ? CURR_BLK_X*2 : CURR_BLK_X+WARP_SIZE) : CURR_BLK_X;

        // CURR_BLK_X runs slower
        if constexpr(NEXT_BLK_X <= MAX_BLK_X) {

                dispatchMSV_kern<NEXT_BLK_X, NEXT_VSIZE>(ctx, param, seqOff_d, seqBuf_d, op, stream);
                return;
        }

        fprintf(stderr, "%s:%d: error unsupported no. of threads (Q=%d) or vector size (%d)\n", __func__, __LINE__, nth, vsize);
        exit(EXIT_FAILURE);
}

__global__ void MSV_finalize_k(const float mu,
                               const float lambda,
                               const double F1,
                               const long long nseq,
                               const long long *__restrict__ seqOffs,
                               const float *score,
                                     double *__restrict__ P,
                                     long long *__restrict__ passNum,
                                     long long *__restrict__ passInd) {

        const long long tid = ((long long)blockIdx.x)*blockDim.x + threadIdx.x;

        if (tid >= nseq) {
                return;
        }
        const int seqLen = seqOffs[tid+1]-seqOffs[tid];

        // p7_bg_SetLength() in p7_bg.c:189
        const float bg_p1 = float(seqLen) / float(seqLen+1);

        // p7_bg_NullOne() in p7_bg.c:357
        // not using the logf() function to do exactly as CPU code
        const float nullsc = float(seqLen) * log(bg_p1) + log(1.0 - bg_p1);

        // p7_Pipeline() in p7_pipeline.c:680
        //seq_score = (usc - nullsc) / eslCONST_LOG2;
        //P = esl_gumbel_surv(seq_score,  om->evparam[p7_MMU],  om->evparam[p7_MLAMBDA]);
        //if (P > pli->F1) return eslOK;
        //
        // ...pass seq to Bias filter...

        const float seq_score = (score[tid] - nullsc) / CONST_LOG2;
        const double p = esl_gumbel_surv_d(seq_score, mu, lambda);

        if (!(p > F1)) {
                unsigned long long n = atomicAdd((unsigned long long *)passNum, 1);
                passInd[n] = tid;
                P[n] = p;
        }
        return;
}

int getBestVsizePerSeq_SSV_k(int M) {

        if      (M <= 256) { return  8; }
        else if (M <= 512) { return 16; }
        return 32;

        //return (M < 256) ? 8 : (M < 512 ? 16 : 32);
}

int getBestVsizePerSeq_MSV_k(int M) {

        if      (M <= 128) { return  4; }
        else if (M <= 256) { return  8; }
        else if (M <= 512) { return 16; }
        return 32;

        //return (M < 256) ? 4 : (M < 512 ? 8 : 16);
}

void cuMSVFilter(cuFilterCtx_t *ctx,
                 oprofile_t *op,
                 double passThres,
                 long long nseq,
                 long long *seqOff_d,
                 unsigned char *seqBuf_d,
                 cudaStream_t stream) {

        if (!ctx || !op || op->msvNVec == 0 || !seqOff_d || !seqBuf_d) {
                fprintf(stderr,
                        "%s:%d: error, one or more parameters are invalid (ctx: "
                        "%p, seqOff_d: %p, seqBuf_d: %p, op: %p, op->nvec: %d!\n",
                        __func__, __LINE__, ctx, seqOff_d, seqBuf_d, op, op ? op->msvNVec : -1);
                exit(EXIT_FAILURE);
        }

        if (nseq > ctx->maxSeqNum) {
                fprintf(stderr,
                        "%s:%d: error, no. of sequences (%lld) larger than "
                        "the maximum supported by context (%lld)\n",
                        __func__, __LINE__, nseq, ctx->maxSeqNum);
                exit(EXIT_FAILURE);
        }

        if (!nseq) {
                return;
        }

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(ctx->device));

        ssvmsv_param_t param;

        param.tec = op->tec_b;
        param.tbm = op->tbm_b;
        param.base = op->base_b;
        param.bias = op->bias_b;
        param.scale = op->scale_b;

        CHECK_CUDA(cudaMemsetAsync(ctx->ssvFailNum_d, 0, sizeof(*ctx->ssvFailNum_d), stream));
        CHECK_CUDA(cudaMemsetAsync(ctx->ssvSeqMaxE_d, 0, sizeof(*ctx->ssvSeqMaxE_d)*nseq, stream));
#if 0
        float et;
        cudaEvent_t start, stop;
        CHECK_CUDA(cudaEventCreate(&start));
        CHECK_CUDA(cudaEventCreate(&stop));
#endif
        // SSV and MSV kernels use a number
        // of threads per sequence equal to
        // op->[sm]svNVec. Each thread work
        // on consecutive uchar vectors
        // of size op->msvVSize. In other
        // words, each threads handles a 
        // vector of the optimized model

        const int nvec = op->ssvNVec;
        const int vsize = op->ssvVSize;

        dim3 grid(DIV_UP(nseq*nvec, NTHREAD));
        dim3 block(NTHREAD);
#if 0
        unsigned char *sbv_h = (unsigned char *)malloc(op->sbv_sz);
        CHECK_CUDA(cudaMemcpy(sbv_h, op->sbv_d, op->sbv_sz, cudaMemcpyDeviceToHost));
        printf("%s:%d: sbv_h:\n", __func__, __LINE__);
        for(int i = 0; i < op->Kp; i++) {
                printf("sbv[%2d]:", i);
                for(int j = 0; j < op->M; j++) {
                        printf(" %3d", sbv_h[i*vsize*nvec + j]);
                }
                printf("\n");
        }
        free(sbv_h);
#endif

#if 0
        CHECK_CUDA(cudaEventRecord(start, 0));
        printf("M: %d, vecS: %d, launching SSV_k<%d><<<%d, %d>>>(nvec: %d), unused bytes per row: %lld, done in",
                op->M, vsize, vsize/4, grid.x, block.x, nvec, nvec*vsize - op->M);
#endif
        // few cases, no need for a dispatcher
        switch(vsize) {
                case  4: SSV_k <4><<<grid, block, 0, stream>>>(param, nvec, op->sbv_d, nseq, seqOff_d, seqBuf_d, ctx->ssvSeqMaxE_d); break;
                case  8: SSV_k< 8><<<grid, block, 0, stream>>>(param, nvec, op->sbv_d, nseq, seqOff_d, seqBuf_d, ctx->ssvSeqMaxE_d); break;
                case 16: SSV_k<16><<<grid, block, 0, stream>>>(param, nvec, op->sbv_d, nseq, seqOff_d, seqBuf_d, ctx->ssvSeqMaxE_d); break;
                case 32: SSV_k<32><<<grid, block, 0, stream>>>(param, nvec, op->sbv_d, nseq, seqOff_d, seqBuf_d, ctx->ssvSeqMaxE_d); break;
                default: fprintf(stderr, "%s:%d: error, unexpected vector size value: %d\n", __FILE__, __LINE__, vsize);
                         exit(EXIT_FAILURE);
        }
        CHECK_ERROR("SSV_k");
        SSV_finalize_k<<<DIV_UP(nseq, NTHREAD), NTHREAD, 0, stream>>>(param,
                                                                      nseq,
                                                                      seqOff_d,
                                                                      ctx->ssvSeqMaxE_d,
                                                                      ctx->ssvFailNum_d,
                                                                      ctx->ssvFailInd_d,
                                                                      ctx->msvScore_d);
        CHECK_ERROR("SSV_finalize_k");
#if 0
        CHECK_CUDA(cudaEventRecord(stop, 0));
        CHECK_CUDA(cudaEventSynchronize(stop));
        CHECK_CUDA(cudaEventElapsedTime(&et, start, stop));
        printf(" %f ms\n", et);
#endif
        // MSV
        CHECK_CUDA(cudaMemcpyAsync(ctx->ssvFailNum_h,
                                   ctx->ssvFailNum_d,
                                   sizeof(*ctx->ssvFailNum_h),
                                   cudaMemcpyDeviceToHost,
                                   stream));

        CHECK_CUDA(cudaStreamSynchronize(stream));

        //printf("%lld seqs successfully scored with SSV\n", nseq-ctx->ssvFailNum_h[0]);
        //printf("%lld seqs should be passed to MSV\n", ctx->ssvFailNum_h[0]);

        if (ctx->ssvFailNum_h[0]) {

                dispatchMSV_kern<MIN_BLK_X, MIN_VSIZE>(ctx, param, seqOff_d, seqBuf_d, op, stream);
        }
        
        CHECK_CUDA(cudaMemsetAsync(ctx->msvPassNum_d, 0, sizeof(*ctx->msvPassNum_d), stream));

        //printf("MU: %f, LAMBDA: %f, F1: %lf\n", op->msvMU, op->msvLAMBDA, passThres);

        // now apply the gumbel survivor function to all scores
        // to compute the sequences that passed the MSV filter 
        MSV_finalize_k<<<DIV_UP(nseq, NTHREAD), NTHREAD, 0, stream>>>(op->msvMU,
                                                                      op->msvLAMBDA,
                                                                      passThres,
                                                                      nseq,
                                                                      seqOff_d,
                                                                      ctx->msvScore_d,
                                                                      ctx->P_d,
                                                                      ctx->msvPassNum_d,
                                                                      ctx->msvPassInd_d);
        CHECK_ERROR("MSV_finalize_k");

        CHECK_CUDA(cudaMemcpyAsync(ctx->msvPassNum_h,
                                   ctx->msvPassNum_d,
                                   sizeof(*ctx->msvPassNum_h),
                                   cudaMemcpyDeviceToHost,
                                   stream));

        CHECK_CUDA(cudaStreamSynchronize(stream));
#if 0
        thrust::sort(thrust::cuda::par_nosync.on(stream),
                     ctx->msvPassInd_d,
                     ctx->msvPassInd_d + ctx->msvPassNum_h[0],
                     thrust::greater<>());

        CHECK_CUDA(cudaDeviceSynchronize());
#endif
#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->msvScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("msv_pass_scores.txt", "w");
        for(long long i = 0; i < nseq; i++) {
                fprintf(fp, "%lld: %f\n", i, score_h[i]);
        }
        fclose(fp);
        free(score_h);
#endif
        CHECK_CUDA(cudaSetDevice(prevDev));

        return;
}
