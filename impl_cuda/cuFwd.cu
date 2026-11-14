/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cudamacro.h"
#include "global.h"
//#include "utils.h"

#include "oprofile.h"
#include "cuFilter.h"
#include "cuFwd.h"

#include "cuda_helpers.cuh"

// for std::sort, used to debug
//#include <algorithm>

#define NTHREAD (64)

#define MIN_NTH   (1)
#define MAX_NTH (512)

#define MIN_NIT  (2)
#define MAX_NIT (16)

#if 0
template<int BDIM_X>
__device__ void print_vect(const char *s, float v) {
        
        const int tidx = threadIdx.x;
        const int tidy = threadIdx.y;
        const unsigned int gmsk = ((1ull << BDIM_X)-1) << ((tidy%(WARP_SIZE/BDIM_X))*BDIM_X);

        if (!tidx) {
                printf("%s:", s);
        }
        __syncwarp(gmsk);

        for(int i = 0; i < BDIM_X; i++) {
                if (tidx == i) {
                        printf(" %f", v);
                }
                __syncwarp(gmsk);
        }
        
        if (!tidx) {
                printf("\n");
        }
        __syncwarp(gmsk);
}
#endif

// New, single-kernel version
template<int BDIM_X,
         int BDIM_Y,
         int Q>
__global__ 
__launch_bounds__(BDIM_X*BDIM_Y)
void Fwd_k(const int opM, // for now just to be sure to do exactly what the CPU code does
           const long long nseq,
           const long long *__restrict__ seqIds,
           const long long *__restrict__ seqOffs,
           const unsigned char *__restrict__ seqData,
           const float *__restrict__ rfv,
           const float *__restrict__ tfv_BM,
           const float *__restrict__ tfv_MM,
           const float *__restrict__ tfv_IM,
           const float *__restrict__ tfv_DM,
           const float *__restrict__ tfv_MD,
           const float *__restrict__ tfv_MI,
           const float *__restrict__ tfv_II,
           const float *__restrict__ tfv_DD,
           const long long *__restrict__ xmxOff,
                 float *__restrict__ xmxBuf,
                 float *__restrict__ score) {

        const int tidx = threadIdx.x;
        const int tidy = threadIdx.y;

        const long long gid = (long long)blockIdx.x*BDIM_Y + tidy;

        if (gid >= nseq) {
                return;
        }
        const long long seqId = seqIds[gid];

        const int seqLen = seqOffs[seqId+1]-seqOffs[seqId];
        const unsigned char *__restrict__ seqPtr = seqData + seqOffs[seqId];

        float *__restrict__ xmx = xmxBuf + xmxOff[gid];

        float locXf[P7O_NXSTATES][P7O_NXTRANS];

        const float pmove = (2.0f + 1.0f)/(float(seqLen) + 2.0f + 1.0f);
        const float ploop = 1.0f - pmove;

        locXf[P7O_E][P7O_LOOP] = 0.5f; //expf(-CONST_LOG2);
        locXf[P7O_E][P7O_MOVE] = 0.5f; //expf(-CONST_LOG2);

        locXf[P7O_N][P7O_LOOP] = ploop;
        locXf[P7O_N][P7O_MOVE] = pmove;
                                        
        locXf[P7O_J][P7O_LOOP] = ploop;
        locXf[P7O_J][P7O_MOVE] = pmove;
                                        
        locXf[P7O_C][P7O_LOOP] = ploop;
        locXf[P7O_C][P7O_MOVE] = pmove;

        float M[Q];
        float D[Q];
        float I[Q];
        
        #pragma unroll
        for(int i = 0; i < Q; i++) {
                M[i] = 0;
                D[i] = 0;
                I[i] = 0;
        }

        // same values for all threads
        float xE = 0.0f;
        float xN = 1.0f;
        float xJ = 0.0f;
        float xB = locXf[P7O_N][P7O_MOVE];
        float xC = 0.0f;

        float totscale = 0.0f;

        // for now just tidx 0
        if (!tidx) {
                xmx[P7X_E    ] = xE;
                xmx[P7X_N    ] = xN;
                xmx[P7X_J    ] = xJ;
                xmx[P7X_B    ] = xB;
                xmx[P7X_C    ] = xC;
                xmx[P7X_SCALE] = 1.0f;

                xmx += P7X_NXCELLS;
        }

        rfv    += tidx;
        tfv_BM += tidx;
        tfv_MM += tidx;
        tfv_IM += tidx;
        tfv_DM += tidx;
        tfv_MD += tidx;
        tfv_MI += tidx;
        tfv_II += tidx;
        tfv_DD += tidx;

        float loc_BM[Q];
        float loc_MM[Q];
        float loc_IM[Q];
        float loc_DM[Q];
        float loc_MD[Q];
        float loc_MI[Q];
        float loc_II[Q];
        float loc_DD[Q];

        #pragma unroll
        for(int j = 0; j < Q; j++) {
                loc_BM[j] = tfv_BM[j*BDIM_X];
                loc_MM[j] = tfv_MM[j*BDIM_X];
                loc_IM[j] = tfv_IM[j*BDIM_X];
                loc_DM[j] = tfv_DM[j*BDIM_X];
                loc_MD[j] = tfv_MD[j*BDIM_X];
                loc_MI[j] = tfv_MI[j*BDIM_X];
                loc_II[j] = tfv_II[j*BDIM_X];
                loc_DD[j] = tfv_DD[j*BDIM_X];
        }

        for(int i = 0; i < seqLen; i++) {

                const float *__restrict__ rfvRow = rfv + seqPtr[i]*Q*BDIM_X;

                float dcv = 0;
                float xEv = 0;
                float xBv = xB;

                float __m = M[Q-1];
                float __d = D[Q-1];
                float __i = I[Q-1];

                __group_shfl_up<BDIM_X, 0>(__m, __d, __i);

                // shM, shI, D contains the values
                // for previous i

                #pragma unroll
                for(int j = 0; j < Q; j++) {

                        float sv = (xBv*loc_BM[j] + //tfv_BM[j*BDIM_X] +
                                    __m*loc_MM[j] + //tfv_MM[j*BDIM_X] +
                                    __i*loc_IM[j] + //tfv_IM[j*BDIM_X] +
                                    __d*loc_DM[j])* //tfv_DM[j*BDIM_X])*
                                   rfvRow[j*BDIM_X];
                        xEv += sv;

                        __m = M[j];
                        __d = D[j];
                        __i = I[j];

                        M[j] = sv;
                        D[j] = dcv;

                        dcv = sv * loc_MD[j]; //tfv_MD[j*BDIM_X];

                        I[j] = __m*loc_MI[j] + //tfv_MI[j*BDIM_X] +
                               __i*loc_II[j];  //tfv_II[j*BDIM_X];
                }

                __group_shfl_up<BDIM_X, 0>(dcv);
                D[0] = 0;

                #pragma unroll
                for(int j = 0; j < Q; j++) {
                        const float d = dcv + D[j];

                        D[j] = d;
                        dcv = d*loc_DD[j]; // tfv_DD[j*BDIM_X];
                }


                // for now let's keep the CPU version's
                // double strategy based on model's length
                if (opM < 100) {
                        //for(int k = 1; k < 4; k++) {
                        for(int k = 1; k < BDIM_X; k++) {

                                __group_shfl_up<BDIM_X, 0>(dcv);

                                #pragma unroll
                                for(int j = 0; j < Q; j++) {
                                        const float d = dcv + D[j];

                                        D[j] = d;
                                        dcv = dcv*loc_DD[j]; // tfv_DD[j*BDIM_X];
                                }
                        }
                } else {
                        //for(int k = 1; k < 4; k++) {
                        for(int k = 1; k < BDIM_X; k++) {

                                int changed = 0;

                                __group_shfl_up<BDIM_X, 0>(dcv);

                                #pragma unroll
                                for(int j = 0; j < Q; j++) {
                                        const float d = D[j];
                                        const float sv = dcv + d;

                                        changed |= (sv > d);

                                        D[j] = sv;
                                        dcv = dcv*loc_DD[j]; // tfv_DD[j*BDIM_X];
                                }

                                if (!__group_any<BDIM_X>(changed)) {
                                        break;
                                }
                        }
                }

                #pragma unroll
                for(int j = 0; j < Q; j++) {
                        xEv += D[j];
                }

                xEv = __group_add<BDIM_X>(xEv);
                xE = xEv;

                xN = xN*locXf[P7O_N][P7O_LOOP];
                xC = xC*locXf[P7O_C][P7O_LOOP] + xE*locXf[P7O_E][P7O_MOVE];
                xJ = xJ*locXf[P7O_J][P7O_LOOP] + xE*locXf[P7O_E][P7O_LOOP];
                xB = xJ*locXf[P7O_J][P7O_MOVE] + xN*locXf[P7O_N][P7O_MOVE];

                float xmx_scale = 1.0f;
                if (xE > 1.0E+4) {
                        xN /= xE;
                        xC /= xE;
                        xJ /= xE;
                        xB /= xE;

                        xEv = 1.0/xE; // cpu ver. uses 1.0

                        #pragma unroll
                        for(int j = 0; j < Q; j++) {
                                M[j] *= xEv;
                                D[j] *= xEv;
                                I[j] *= xEv;
                        }

                        xmx_scale = xE;
                        totscale += log(xE); // cpu ver. uses log()
                        xE = 1.0f;
                }

                if (!tidx) {
                        xmx[i*P7X_NXCELLS + P7X_E    ] = xE;
                        xmx[i*P7X_NXCELLS + P7X_N    ] = xN;
                        xmx[i*P7X_NXCELLS + P7X_J    ] = xJ;
                        xmx[i*P7X_NXCELLS + P7X_B    ] = xB;
                        xmx[i*P7X_NXCELLS + P7X_C    ] = xC;
                        xmx[i*P7X_NXCELLS + P7X_SCALE] = xmx_scale;
                }
        }

        if (!tidx) {
                score[seqId] = totscale + log(xC*locXf[P7O_C][P7O_MOVE]); // c ver. uses log()
        }

        return;
}

template<int CURR_NTH, // old: vsize
         int CURR_NIT> //      nvec
void dispatchFwd_kern(cuFilterCtx_t *ctx,
                      long long *seqOff_d,
                      unsigned char *seqBuf_d,
                      oprofile_t *op,
                      cudaStream_t stream) {

        static_assert(CURR_NTH >= MIN_NTH && CURR_NTH <= MAX_NTH);
        static_assert(CURR_NIT >= MIN_NIT && CURR_NIT <= MAX_NIT);

        const int nth = op->fwdVSize; // nth
        const int nit = op->fwdNVec;  // nit

        if (nth == CURR_NTH && nit == CURR_NIT) {

                constexpr int BX = CURR_NTH;
                constexpr int BY = (CURR_NTH <= WARP_SIZE) ? NTHREAD/CURR_NTH : 1;

                const long long vitPassNum = ctx->vitPassNum_h[0];

                const dim3 block(BX, BY);
                const dim3 grid(DIV_UP(vitPassNum, block.y));

                Fwd_k<BX, BY, CURR_NIT>
                       <<<grid, block, 0, stream>>>(op->M,
                                                    vitPassNum, ctx->vitPassInd_d,
                                                    seqOff_d, seqBuf_d,
                                                    op->rfv_d, 
                                                    op->tfv_BM_d, op->tfv_MM_d,
                                                    op->tfv_IM_d, op->tfv_DM_d,
                                                    op->tfv_MD_d, op->tfv_MI_d,
                                                    op->tfv_II_d, op->tfv_DD_d,
                                                    ctx->fwdXmxOff_d, ctx->fwdXmxBuf_d,
                                                    ctx->fwdScore_d);
                CHECK_ERROR("Fwd_k");
                return;
        }

        constexpr int NEXT_NIT = (CURR_NIT == MAX_NIT) ? MIN_NIT    : CURR_NIT+1;
        constexpr int NEXT_NTH = (CURR_NIT == MAX_NIT) ? CURR_NTH*2 : CURR_NTH;

        // CURR_NTH runs slower
        if constexpr(NEXT_NTH <= MAX_NTH) {

                dispatchFwd_kern<NEXT_NTH, NEXT_NIT>(ctx, seqOff_d, seqBuf_d, op, stream);
                return;
        }

        fprintf(stderr, "%s:%d: error unsupported no. of threads (%d) or iterations (%d)\n", __func__, __LINE__, nth, nit);
        exit(EXIT_FAILURE);
}

#if 0
// runtime to compile-time dispatch for cudaOccupancyMaxActiveBlocksPerMultiprocessor()
template<int CURR_NTH,
         int CURR_NIT>
int findMaxActiveBlocks_Fwd_k(int nth, int nvec) {

        int numBlocks=-1;

        // check if the current compile-time parameters match the runtime parameters
        if (CURR_NTH == nth && CURR_NIT == nvec) {

                constexpr int BX = CURR_NTH;
                constexpr int BY = (CURR_NTH <= WARP_SIZE) ? NTHREAD/CURR_NTH : 1;

                CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&numBlocks,
                                                                         Fwd_k<BX, BY, CURR_NIT>,
                                                                         BX*BY, 0));
                return numBlocks;
        }

        constexpr int NEXT_NIT = (CURR_NIT == MAX_NIT) ? MIN_NIT    : CURR_NIT+1;
        constexpr int NEXT_NTH = (CURR_NIT == MAX_NIT) ? CURR_NTH*2 : CURR_NTH;

        // CURR_NTH runs slower
        if constexpr(NEXT_NTH <= MAX_NTH) {

                return findMaxActiveBlocks_Fwd_k<NEXT_NTH, NEXT_NIT>(nth, nvec);
        }

        fprintf(stderr, "%s:%d: error unsupported number of threads (%d) or vector size (%d)\n", __func__, __LINE__, nth, nvec);
        exit(EXIT_FAILURE);
}

static int getMaxActiveBlocks_Fwd_k(int nth, int nvec) {

        return findMaxActiveBlocks_Fwd_k<MIN_NTH, MIN_NIT>(nth, nvec);
}
#endif

#if 0
static unsigned int next_pow2(unsigned int x) {
    x -= 1;

    #pragma unroll
    for(int i = 1; i <= sizeof(x)*8 / 2; i *= 2) {
        x |= x >> i;
    }
    return x+1;
}
#endif

int getBestNthPerSeq_Fwd_k(int M) {

        if (M == 1) return 1;

        // privilege nth = 32, if possible
        int nit_32 = DIV_UP(M, WARP_SIZE);
        if (nit_32 >= MIN_NIT && nit_32 <= MAX_NIT) {
                return WARP_SIZE;
        }

        // largest power of two < 32 where nit == 2
        for(int nth = WARP_SIZE/2; nth >= 1; nth /= 2) {
                if (DIV_UP(M, nth) == 2) {
                        return nth;
                }
        }

        // fallback: smallest power of two x such that MIN_NIT <= ceil(M/x) <= MAX_NIT
        int min_nth = DIV_UP(M, MAX_NIT);
        int min_nth_pow2 = next_pow2(min_nth);

        if (DIV_UP(M, min_nth_pow2) >= MIN_NIT) {
                return min_nth_pow2;
        }
        
        fprintf(stderr,
                "%s:%d: error during heuristic for Forward vector size! "
                "No valid power of two exists for M: %d, MIN_NIT: %d, MAX_NIT: %d\n",
                __FILE__, __LINE__, M, MIN_NIT, MAX_NIT);
        exit(EXIT_FAILURE);
}

__device__ double esl_exp_surv_d(double x, double mu, double lambda) {

      return (x < mu) ? 1.0 : exp(-lambda * (x-mu));
}

__global__ void Fwd_finalize_k(const float tau,
                               const float lambda,
                               const double F3,
                               const long long nseq,
                               const long long *__restrict__ seqIds,
                               const float *__restrict__ biasScore,
                               const float *__restrict__ fwdScore,
                                     long long *__restrict__ passSrc,
                                     long long *__restrict__ passNum,
                                     long long *__restrict__ passInd,
                                     float     *__restrict__ passScr) {

        const long long tid = ((long long)blockIdx.x)*blockDim.x + threadIdx.x;

        if (tid >= nseq) {
                return;
        }

        const long long seqId = seqIds[tid];

        //seq_score = (fwdsc-filtersc) / eslCONST_LOG2;
        //P = esl_exp_surv(seq_score,  om->evparam[p7_FTAU],  om->evparam[p7_FLAMBDA]);
        //if (P > pli->F3) return eslOK;
        //pli->n_past_fwd++;

        const float fscore = fwdScore[seqId];
        const float bscore = biasScore[seqId];

        const float seq_score = (fscore - bscore) / CONST_LOG2;
        const double p = esl_exp_surv_d(seq_score, tau, lambda);

        if (!(p > F3)) {
                unsigned long long n = atomicAdd((unsigned long long *)passNum, 1);
                passInd[n] = seqId;
                passScr[n] = fscore;

                passSrc[n] = tid; // xmx buffers are indexed directly
        }

        return;
}

template<int BDIM_X,
         typename VAL_T>
__device__ __forceinline__ VAL_T __block_incsum(VAL_T *v) {

        const int lid = threadIdx.x%WARP_SIZE;
        const int wid = threadIdx.x/WARP_SIZE;

        const int NWARP = BDIM_X/WARP_SIZE;

        __shared__ VAL_T sh[NWARP];

        #pragma unroll
        for(int i = 1; i < WARP_SIZE; i *= 2) {
                v[0] += (lid >= i)*__shfl_up_sync(FULL_MASK, v[0], i);
        }

        if (lid == WARP_SIZE-1) {
                sh[wid] = v[0];
        }
        __syncthreads();

        if (wid == 0) {
                VAL_T tmp = (lid < NWARP) ? sh[lid] : 0;

                #pragma unroll
                for(int i = 1; i < WARP_SIZE; i *= 2) {
                        tmp += (lid >= i)*__shfl_up_sync(FULL_MASK, tmp, i);
                }
                __syncwarp();

                if (lid < NWARP) {
                        sh[lid] = tmp;
                }
        }
        __syncthreads();

        v[0] += wid ? sh[wid-1] : 0;
        VAL_T ret = sh[NWARP-1];

        __syncthreads();

        return ret;
}

template<int BDIM_X>
__global__ void getXmxOffs_k(const long long nseq,
                             const long long *__restrict__ seqIds,
                             const long long *__restrict__ seqOff,
                                   long long *__restrict__ xmxOff) {
        
        const int tidx = threadIdx.x;

        long long goff = 0;
        for(long long i = 0; i < nseq; i += BDIM_X) {

                long long xmxLen = 0;

                if (i+tidx < nseq) {

                        const long long seqId = seqIds[i+tidx];
                        const long long seqLen = seqOff[seqId+1]-seqOff[seqId];

                        // each xmx array has length (seqLen+1)*P7X_NXCELLS
                        xmxLen = (seqLen + 1)*P7X_NXCELLS; 
                }

                long long toff = xmxLen;
                long long bsum = __block_incsum<BDIM_X>(&toff);

                if (i+tidx < nseq) {
                        xmxOff[i+tidx] = goff + toff-xmxLen;
                }
                goff += bsum;                
        }

        if (!tidx) {
                xmxOff[nseq] = goff;
        }
        return;
}

template<int BDIM_X>
__global__ void compactXmx_k(const long long nseq,

                             const long long *__restrict__ seqIds,
                             const long long *__restrict__ seqOff,
                             const long long *__restrict__ fwdPassSrc,

                             const long long *__restrict__ xmxSrcOff,
                             const     float *__restrict__ xmxSrcBuf,

                             const long long *__restrict__ xmxDstOff,
                                       float *__restrict__ xmxDstBuf) {
        const int tidx = threadIdx.x;        
        const int tidy = threadIdx.y;

        const long long gid = ((long long)blockIdx.x)*blockDim.y + tidy;
        if (gid >= nseq) {
                return;
        }

        const long long seqId  = seqIds[gid];
        const long long seqLen = seqOff[seqId+1]-seqOff[seqId] + 1;

        const long long src_index = fwdPassSrc[gid];

        const float *__restrict__ sptr = xmxSrcBuf + xmxSrcOff[src_index];
              float *__restrict__ dptr = xmxDstBuf + xmxDstOff[      gid];

        const long long ncopy = seqLen*P7X_NXCELLS;

        for(long long i = 0; i < ncopy; i += BDIM_X) {
                if (i+tidx < ncopy) {
                        dptr[i+tidx] = sptr[i+tidx];
                }
        }

        return;
}

void dumpXMXBuf(const char *fname,
                const long long nseq,
                const long long *seqInd_d,
                const long long *xmxOff_d,
                const float     *xmxBuf_d,
                cudaStream_t stream) {

        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *seqInd_h = (long long *)malloc(sizeof(*seqInd_h)*nseq);
        if (!seqInd_h) {
                fprintf(stderr,
                        "%s:%d: error, cannot allocate %llu bytes!\n",
                        __func__, __LINE__, sizeof(*seqInd_h)*nseq);
                exit(EXIT_FAILURE);
        }
        CHECK_CUDA(cudaMemcpy(seqInd_h,
                              seqInd_d,
                              sizeof(*seqInd_h)*nseq,
                              cudaMemcpyDeviceToHost));

        //std::sort(seqInd_h, seqInd_h+nseq);

        long long *xmxOff_h = (long long *)malloc(sizeof(*xmxOff_h)*(nseq+1));
        if (!xmxOff_h) {
                fprintf(stderr,
                        "%s:%d: error, cannot allocate %llu bytes!\n",
                        __func__, __LINE__, sizeof(*xmxOff_h)*nseq);
                exit(EXIT_FAILURE);
        }
        CHECK_CUDA(cudaMemcpy(xmxOff_h,
                              xmxOff_d,
                              sizeof(*xmxOff_h)*(nseq+1),
                              cudaMemcpyDeviceToHost));
                
        const long long xmxBufTotLen = xmxOff_h[nseq];

        float *xmxBuf_h = (float *)malloc(sizeof(*xmxBuf_h)*xmxBufTotLen);
        if (!xmxBuf_h) {
                fprintf(stderr,
                        "%s:%d: error, cannot allocate %llu bytes!\n",
                        __func__, __LINE__, sizeof(*xmxBuf_h)*xmxBufTotLen);
                exit(EXIT_FAILURE);
        }
        CHECK_CUDA(cudaMemcpy(xmxBuf_h,
                              xmxBuf_d,
                              sizeof(*xmxBuf_h)*xmxBufTotLen,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen(fname, "w");
        for(int i = 0; i < nseq; i++) {

                const long long curr_off = xmxOff_h[i  ];
                const long long next_off = xmxOff_h[i+1];

                fprintf(fp, "%lld:\n", seqInd_h[i]);

                const long long len = next_off-curr_off;

                for(int j = 0; j < len; j++) {
                        fprintf(fp, " %15f", xmxBuf_h[curr_off + j]);
                        if (((j+1) % P7X_NXCELLS) == 0) {
                                fprintf(fp, "\n");
                        }
                }
        }
        fclose(fp);

        free(seqInd_h);
        free(xmxOff_h);
        free(xmxBuf_h);

        return;
}

void cuFwdFilter(cuFilterCtx_t *ctx,
                 oprofile_t *op,
                 double passThres,
                 long long *seqOff_d,
                 unsigned char *seqBuf_d,
                 cudaStream_t stream) {

        if (!ctx || !op || !seqOff_d || !seqBuf_d) {
                fprintf(stderr,
                        "%s:%d: error one or more parameters are invalid (ctx: "
                        "%p, seqOff_d: %p, seqBuf_d: %p, op: %p\n",
                        __func__, __LINE__, ctx, seqOff_d, seqBuf_d, op);
                exit(EXIT_FAILURE);
        }

        if (ctx->vitPassNum_h[0] > ctx->maxSeqNum) {
                fprintf(stderr,
                        "%s:%d: error, no. of sequences (%lld) larger than "
                        "the maximum supported by context (%lld)\n",
                        __func__, __LINE__, ctx->vitPassNum_h[0], ctx->maxSeqNum);
                exit(EXIT_FAILURE);
        }

        if (!ctx->vitPassNum_h[0]) {
                ctx->fwdPassNum_h[0] = 0;
                return;
        }

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(ctx->device));

        // compute offsets for XMX arrays for sequences
        // that passed Viterbi and reallocate them, if necessary
        getXmxOffs_k<1024><<<1, 1024, 0, stream>>>(ctx->vitPassNum_h[0],
                                                   ctx->vitPassInd_d,
                                                   seqOff_d,
                                                   ctx->fwdXmxOff_d); // this is allocated with maxSeqNum
        CHECK_ERROR("getXmxOffs_k");

        long long vitPassXMXTotLen;
        CHECK_CUDA(cudaMemcpyAsync(&vitPassXMXTotLen,
                                   ctx->fwdXmxOff_d + ctx->vitPassNum_h[0],
                                   sizeof(vitPassXMXTotLen),
                                   cudaMemcpyDeviceToHost,
                                   stream));

        CHECK_CUDA(cudaStreamSynchronize(stream));
        //printf("vitPassXMXTotLen: %lld\n", vitPassXMXTotLen);

        if (vitPassXMXTotLen > ctx->xmxBufLen) {
                
                CHECK_CUDA(cudaFree(ctx->fwdXmxBuf_d));
                CHECK_CUDA(cudaFree(ctx->bckXmxBuf_d));
                CHECK_CUDA(cudaFree(ctx->bckHasOwnScale_d));
                
                ctx->xmxBufLen = vitPassXMXTotLen;

                CHECK_CUDA(cudaMalloc(&ctx->fwdXmxBuf_d, sizeof(*ctx->fwdXmxBuf_d)*ctx->xmxBufLen));
                CHECK_CUDA(cudaMalloc(&ctx->bckXmxBuf_d, sizeof(*ctx->bckXmxBuf_d)*ctx->xmxBufLen));
                CHECK_CUDA(cudaMalloc(&ctx->bckHasOwnScale_d, sizeof(*ctx->bckHasOwnScale_d)*ctx->xmxBufLen));
        }

        const int vsize = op->fwdVSize;
        if (vsize <= 0 || (vsize & (vsize-1))) {
                fprintf(stderr,
                        "%s:%d: error, vsize is either <= 0 or not a power of 2! (%d)\n",
                        __func__, __LINE__, vsize);
                exit(EXIT_FAILURE);
        }
        //const int nvec = op->fwdNVec;

        dispatchFwd_kern<MIN_NTH, MIN_NIT>(ctx, seqOff_d, seqBuf_d, op, stream);

#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *vitPassInd_h = (long long *)malloc(sizeof(*vitPassInd_h)*ctx->vitPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(vitPassInd_h,
                              ctx->vitPassInd_d,
                              sizeof(*vitPassInd_h)*ctx->vitPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(vitPassInd_h, vitPassInd_h+ctx->vitPassNum_h[0]);

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->fwdScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("forward_scores.txt", "w");
        for(int i = 0; i < ctx->vitPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %f\n", vitPassInd_h[i], score_h[vitPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(vitPassInd_h);
#endif
#if 0
        dumpXMXBuf("viterbi_xmx.txt",
                   ctx->vitPassNum_h[0],
                   ctx->vitPassInd_d,
                   ctx->fwdXmxOff_d,
                   ctx->fwdXmxBuf_d,
                   stream);
#endif
        CHECK_CUDA(cudaMemsetAsync(ctx->fwdPassNum_d, 0, sizeof(*ctx->fwdPassNum_d), stream));

        const int nth = NTHREAD;
        const int nbl = DIV_UP(ctx->vitPassNum_h[0], NTHREAD);

        Fwd_finalize_k<<<nbl, nth, 0, stream>>>(op->fwdTAU,
                                                op->fwdLAMBDA,
                                                passThres,
                                                ctx->vitPassNum_h[0],
                                                ctx->vitPassInd_d,
                                                ctx->biasScore_d,
                                                ctx->fwdScore_d,
                                                ctx->fwdPassSrc_d,
                                                ctx->fwdPassNum_d,
                                                ctx->fwdPassInd_d,
                                                ctx->fwdPassScr_d);
        CHECK_ERROR("Fwd_finalize_k");

        CHECK_CUDA(cudaMemcpyAsync(ctx->fwdPassNum_h,
                                   ctx->fwdPassNum_d,
                                   sizeof(*ctx->fwdPassNum_h),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *fwdPassInd_h = (long long *)malloc(sizeof(*fwdPassInd_h)*ctx->fwdPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(fwdPassInd_h,
                              ctx->fwdPassInd_d,
                              sizeof(*fwdPassInd_h)*ctx->fwdPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(fwdPassInd_h, fwdPassInd_h+ctx->fwdPassNum_h[0]);

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->fwdScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("forward_pass_scores.txt", "w");
        for(int i = 0; i < ctx->fwdPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %f\n", fwdPassInd_h[i], score_h[fwdPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(fwdPassInd_h);
#endif

        if (ctx->fwdPassNum_h[0]) {
                // now compact the XMX buffers computed by the forward kernel
                // for all sequences that passed Viterbi into only those that
                // passed Forward
                getXmxOffs_k<1024><<<1, 1024, 0, stream>>>(ctx->fwdPassNum_h[0],
                                                           ctx->fwdPassInd_d,
                                                           seqOff_d,
                                                           ctx->bckXmxOff_d); // ctx->bckXmxOff_d values will be
                                                                              // used by the Backward filter too
                CHECK_ERROR("getXmxOffs_k");

                long long fwdPassXMXTotLen;
                CHECK_CUDA(cudaMemcpyAsync(&fwdPassXMXTotLen,
                                           ctx->bckXmxOff_d + ctx->fwdPassNum_h[0],
                                           sizeof(fwdPassXMXTotLen),
                                           cudaMemcpyDeviceToHost,
                                           stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));

                //printf("fwdPassXMXTotLen: %lld\n", fwdPassXMXTotLen);

                if (fwdPassXMXTotLen > vitPassXMXTotLen) {
                        fprintf(stderr,
                                "%s:%d: error, total xmx buffer length increased after Forward, %lld to %lld!\n",
                                __func__, __LINE__, vitPassXMXTotLen, fwdPassXMXTotLen);
                        exit(EXIT_FAILURE);
                }

                dim3 block(WARP_SIZE, NTHREAD/WARP_SIZE);
                dim3 grid(DIV_UP(ctx->fwdPassNum_h[0], block.y));

                compactXmx_k<WARP_SIZE><<<grid, block, 0, stream>>>(ctx->fwdPassNum_h[0],
                                                                    ctx->fwdPassInd_d,
                                                                    seqOff_d,
                                                                    ctx->fwdPassSrc_d,
                                                                    ctx->fwdXmxOff_d,  // src, non-compacted xmx buffers
                                                                    ctx->fwdXmxBuf_d,
                                                                    ctx->bckXmxOff_d,  // dst, compacted xmx buffers
                                                                    ctx->bckXmxBuf_d); // (use ctx->bckXmxBuf_d as a temporary)
                CHECK_ERROR("compactXmx_k");

                CHECK_CUDA(cudaMemcpyAsync(ctx->fwdXmxOff_d,
                                           ctx->bckXmxOff_d,
                                           sizeof(*ctx->fwdXmxOff_d)*(ctx->fwdPassNum_h[0]+1),
                                           cudaMemcpyDeviceToDevice,
                                           stream))

                CHECK_CUDA(cudaMemcpyAsync(ctx->fwdXmxBuf_d,
                                           ctx->bckXmxBuf_d,
                                           sizeof(*ctx->fwdXmxBuf_d)*fwdPassXMXTotLen,
                                           cudaMemcpyDeviceToDevice,
                                           stream))
                CHECK_CUDA(cudaStreamSynchronize(stream));
#if 0
                dumpXMXBuf("forward_xmx.txt",
                           ctx->fwdPassNum_h[0],
                           ctx->fwdPassInd_d,
                           ctx->fwdXmxOff_d,
                           ctx->fwdXmxBuf_d,
                           stream);
#endif
        }

        CHECK_CUDA(cudaSetDevice(prevDev));

        return;
}
