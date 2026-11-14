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
#include "cuBck.h"

#include "cuda_helpers.cuh"

// for std::sort, used to debug
//#include <algorithm>

#define NTHREAD (64)

// same as FWD
#define MIN_NTH   (1)
#define MAX_NTH (512)

#define MIN_NIT  (2)
#define MAX_NIT (16)

template<int BDIM_X,
         int BDIM_Y,
         int Q>
__global__ 
__launch_bounds__(BDIM_X*BDIM_Y)
void Bck_k(const long long nseq,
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
           const long long *__restrict__ fwdXmxOff, // could pass one, as it's the same as bckXmxOff
           const     float *__restrict__ fwdXmxBuf,
           const long long *__restrict__ bckXmxOff,
                     float *__restrict__ bckXmxBuf,
             unsigned char *__restrict__ hasOwnScale,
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

        const float *__restrict__ fwdXMX = fwdXmxBuf + fwdXmxOff[gid];
              float *__restrict__ bckXMX = bckXmxBuf + bckXmxOff[gid];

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

        unsigned char ownScale = 0;

        // same values for all threads
        float xJ = 0.0f;
        float xB = 0.0f;
        float xN = 0.0f;
        float xC =    locXf[P7O_C][P7O_MOVE];
        float xE = xC*locXf[P7O_E][P7O_MOVE];

        float xEv = xE;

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

        float M[Q];
        float D[Q];
        float I[Q];
        
        #pragma unroll
        for(int j = 0; j < Q; j++) {
                M[j] = xEv;
                D[j] = xEv;
                I[j] = 0;
        }

        float dcv = 0.0f;
        // initially all threads hold the same value
        float dpv = D[Q-1]; // __group_shfl_down<BDIM_X, 0>(dpv);

        #pragma unroll
        for(int j = Q-1; j >= 0; j--) {

                dcv = dpv*loc_DD[j]; //tfv_DD[j*BDIM_X];
                D[j] += dcv;
                dpv = D[j];
        }


        //#pragma unroll
        for(int i = 1; i < BDIM_X; i++) {

                __group_shfl_down<BDIM_X, 0>(dcv);

                #pragma unroll
                for(int j = Q-1; j >= 0; j--) {
                        dcv *= loc_DD[j]; //tfv_DD[j*BDIM_X];
                        D[j] += dcv;
                }
        }
        
        dcv = D[0];
        __group_shfl_down<BDIM_X, 0>(dcv);
        
        #pragma unroll
        for(int j = Q-1; j >= 0; j--) {

                M[j] += dcv*loc_MD[j]; //tfv_MD[j*BDIM_X];
                dcv = D[j];
        }

        const float fwd_scale = fwdXMX[seqLen*P7X_NXCELLS + P7X_SCALE];
        if (fwd_scale > 1.0f) {
                xE /= fwd_scale;
                xN /= fwd_scale;
                xC /= fwd_scale;
                xJ /= fwd_scale;
                xB /= fwd_scale;

                xEv = 1.0 / fwd_scale;

                #pragma unroll
                for(int i = 0; i < Q; i++) {
                        M[i] *= xEv;
                        D[i] *= xEv;
                        I[i] *= xEv;
                }
        }
        float totscale = log(fwd_scale); // c code uses log() instead of logf()...
        if (!tidx) {
                bckXMX[seqLen*P7X_NXCELLS + P7X_E    ] = xE;
                bckXMX[seqLen*P7X_NXCELLS + P7X_N    ] = xN;
                bckXMX[seqLen*P7X_NXCELLS + P7X_J    ] = xJ;
                bckXMX[seqLen*P7X_NXCELLS + P7X_B    ] = xB;
                bckXMX[seqLen*P7X_NXCELLS + P7X_C    ] = xC;
                bckXMX[seqLen*P7X_NXCELLS + P7X_SCALE] = fwd_scale;
        }

        for(int i = seqLen-1; i > 0; i--) {

                // phase 1

                const float *rfvRow = rfv + seqPtr[i]*Q*BDIM_X;

                float tmmv = loc_MM[0]; //tfv_MM[0];
                float timv = loc_IM[0]; //tfv_IM[0];
                float tdmv = loc_DM[0]; //tfv_DM[0];
                float  mpv = M[0]*rfvRow[0];

                __group_shfl_down<BDIM_X, 0>(tmmv, timv, tdmv, mpv);

                float xBv = 0.0f;

                #pragma unroll
                for(int j = Q-1; j >= 0; j--) {

                        const float ipv = I[j];
                        I[j] = ipv*loc_II[j] + mpv*timv; //tfv_II[j*BDIM_X] + mpv*timv;
                        D[j] = mpv*tdmv;

                        const float mcv = ipv*loc_MI[j] + mpv*tmmv; //tfv_MI[j*BDIM_X] + mpv*tmmv;

                        mpv = M[j]*rfvRow[j*BDIM_X];

                        M[j] = mcv;

                        tdmv = loc_DM[j]; //tfv_DM[j*BDIM_X];
                        timv = loc_IM[j]; //tfv_IM[j*BDIM_X];
                        tmmv = loc_MM[j]; //tfv_MM[j*BDIM_X];

                        xBv += mpv*loc_BM[j]; //tfv_BM[j*BDIM_X];
                }

                
                // phase 2

                xBv = __group_add<BDIM_X>(xBv);
                xB = xBv;

                xC = xC*locXf[P7O_C][P7O_LOOP];
                xJ = xB*locXf[P7O_J][P7O_MOVE] + xJ*locXf[P7O_J][P7O_LOOP];
                xN = xB*locXf[P7O_N][P7O_MOVE] + xN*locXf[P7O_N][P7O_LOOP];
                xE = xC*locXf[P7O_E][P7O_MOVE] + xJ*locXf[P7O_E][P7O_LOOP];

                xEv = xE;

                
                // phase 3

                //float dpv;
                dpv = D[0] + xEv;
                __group_shfl_down<BDIM_X, 0>(dpv);

                #pragma unroll
                for(int j = Q-1; j >= 0; j--) {

                        // float dcv;
                        dcv = dpv*loc_DD[j]; //tfv_DD[j*BDIM_X];
                        D[j] += dcv + xEv;
                        dpv = D[j];
                        M[j] += xEv;
                }


                // phase 4
                //#pragma unroll
                for(int k = 1; k < BDIM_X; k++) {
                        
                        __group_shfl_down<BDIM_X, 0>(dcv);

                        #pragma unroll
                        for(int j = Q-1; j >= 0; j--) {
                                dcv *= loc_DD[j]; //tfv_DD[j*BDIM_X];
                                D[j] += dcv;
                        }
                }


                //phase 5
                dcv = D[0];
                __group_shfl_down<BDIM_X, 0>(dcv);

                #pragma unroll
                for(int j = Q-1; j >= 0; j--) {

                        M[j] += dcv*loc_MD[j]; //tfv_MD[j*BDIM_X];
                        dcv = D[j];
                }


                // sparse rescaling

                if (xB > 1.0E+16) {
                        ownScale = 1;
                }

                float bck_scale;
                if (ownScale) {        bck_scale = (xB > 1.0E+4) ? xB : 1.0f; }
                else          {        bck_scale = fwdXMX[i*P7X_NXCELLS + P7X_SCALE]; }
        
                if (bck_scale > 1.0f) {
                        xE /= bck_scale;
                        xN /= bck_scale;
                        xC /= bck_scale;
                        xJ /= bck_scale;
                        xB /= bck_scale;

                        xBv = 1.0 / bck_scale;

                        #pragma unroll
                        for(int i = 0; i < Q; i++) {
                                M[i] *= xBv;
                                D[i] *= xBv;
                                I[i] *= xBv;
                        }
                }
                totscale += log(bck_scale); // c code uses log() instead of logf()...
                if (!tidx) {
                        bckXMX[i*P7X_NXCELLS + P7X_E    ] = xE;
                        bckXMX[i*P7X_NXCELLS + P7X_N    ] = xN;
                        bckXMX[i*P7X_NXCELLS + P7X_J    ] = xJ;
                        bckXMX[i*P7X_NXCELLS + P7X_B    ] = xB;
                        bckXMX[i*P7X_NXCELLS + P7X_C    ] = xC;
                        bckXMX[i*P7X_NXCELLS + P7X_SCALE] = bck_scale;
                }
        }

        // termination
        float xBv = 0.0f;
                
        const float *rfvRow = rfv + seqPtr[0]*Q*BDIM_X;

        #pragma unroll
        for(int j = 0; j < Q; j++) {
        //for(int j = Q-1; j >= 0; j--) {
                xBv += M[j]*
                       rfvRow[j*BDIM_X]*
                       loc_BM[j]; //tfv_BM[j*BDIM_X];
        }
                
        xB = __group_add<BDIM_X>(xBv);
        xN = xB*locXf[P7O_N][P7O_MOVE] + xN*locXf[P7O_N][P7O_LOOP];

        if (!tidx) {
                bckXMX[P7X_E    ] = 0.0f;
                bckXMX[P7X_N    ] = xN;
                bckXMX[P7X_J    ] = 0.0f;
                bckXMX[P7X_B    ] = xB;
                bckXMX[P7X_C    ] = 0.0f;
                bckXMX[P7X_SCALE] = 1.0f;

                // save ownScale
                hasOwnScale[gid] = ownScale;

                if (score) {
                        score[seqId] = totscale + log(xN); // c ver. uses log()
                }
        }
        return;
}

template<int CURR_NTH, // old: vsize
         int CURR_NIT> //      nvec
void dispatchBck_kern(cuFilterCtx_t *ctx,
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

                const long long fwdPassNum = ctx->fwdPassNum_h[0];

                const dim3 block(BX, BY);
                const dim3 grid(DIV_UP(fwdPassNum, block.y));

                Bck_k<BX, BY, CURR_NIT>
                     <<<grid, block, 0, stream>>>(fwdPassNum,
                                                       ctx->fwdPassInd_d,
                                                  seqOff_d, seqBuf_d,
                                                  op->rfv_d,
                                                  op->tfv_BM_d, op->tfv_MM_d,
                                                  op->tfv_IM_d, op->tfv_DM_d,
                                                  op->tfv_MD_d, op->tfv_MI_d,
                                                  op->tfv_II_d, op->tfv_DD_d,
                                                  ctx->fwdXmxOff_d, ctx->fwdXmxBuf_d,
                                                  ctx->bckXmxOff_d, ctx->bckXmxBuf_d,
                                                  ctx->bckHasOwnScale_d, ctx->bckScore_d); 
                CHECK_ERROR("Bck_k");
                return;
        }

        constexpr int NEXT_NIT = (CURR_NIT == MAX_NIT) ? MIN_NIT    : CURR_NIT+1;
        constexpr int NEXT_NTH = (CURR_NIT == MAX_NIT) ? CURR_NTH*2 : CURR_NTH;

        // CURR_NTH runs slower
        if constexpr(NEXT_NTH <= MAX_NTH) {

                dispatchBck_kern<NEXT_NTH, NEXT_NIT>(ctx, seqOff_d, seqBuf_d, op, stream);
                return;
        }

        fprintf(stderr, "%s:%d: error unsupported no. of threads (%d) or iterations (%d)\n", __func__, __LINE__, nth, nit);
        exit(EXIT_FAILURE);
}

#if 0
static void dumpXMXBuf(const char *fname,
                const long long nseq,
                const long long *seqInd_d,
                const long long *xmxOff_d,
                const float     *xmxBuf_d,
                cudaStream_t stream) {

        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *seqInd_h = (long long *)malloc(sizeof(*seqInd_h)*nseq);
        if (!seqInd_h) {
                fprintf(stderr,
                        "%s:%d: error, cannot allocate %zu bytes!\n",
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
                        "%s:%d: error, cannot allocate %zu bytes!\n",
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
                        "%s:%d: error, cannot allocate %zu bytes!\n",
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
#endif

void cuBckFilter(cuFilterCtx_t *ctx,
                 oprofile_t *op,
                 long long *offs_d,
                 unsigned char *seqs_d,
                 cudaStream_t stream) {

        if (!ctx || !op || !offs_d || !seqs_d) {
                fprintf(stderr,
                        "%s:%d: error one or more parameters are invalid (ctx: "
                        "%p, offs_d: %p, seqs_d: %p, op: %p\n",
                        __func__, __LINE__, ctx, offs_d, seqs_d, op);
                exit(EXIT_FAILURE);
        }

        if (ctx->fwdPassNum_h[0] > ctx->maxSeqNum) {
                fprintf(stderr,
                        "%s:%d: error, no. of sequences (%lld) larger than "
                        "the maximum supported by context (%lld)\n",
                        __func__, __LINE__, ctx->fwdPassNum_h[0], ctx->maxSeqNum);
                exit(EXIT_FAILURE);
        }

        if (!ctx->fwdPassNum_h[0]) {
                ctx->bckPassNum_h[0] = 0;
                return;
        }

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(ctx->device));

        const int vsize = op->fwdVSize;
        if (vsize <= 0 || (vsize & (vsize-1))) {
                fprintf(stderr,
                        "%s:%d: error, vsize is either <= 0 or not a power of 2! (%d)\n",
                        __func__, __LINE__, vsize);
                exit(EXIT_FAILURE);
        }

        dispatchBck_kern<MIN_NTH, MIN_NIT>(ctx, offs_d, seqs_d, op, stream);

        // not necessary but kept for consistency
        CHECK_CUDA(cudaMemcpyAsync(ctx->bckPassInd_d,
                                   ctx->fwdPassInd_d,
                                   sizeof(*ctx->bckPassInd_d)*ctx->fwdPassNum_h[0],
                                   cudaMemcpyDeviceToDevice,
                                   stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));

        ctx->bckPassNum_h[0] = ctx->fwdPassNum_h[0];
#if 0
        // NO SCORE COMPUTED BY BACKWARD RIGHT NOW...
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *bckPassInd_h = (long long *)malloc(sizeof(*bckPassInd_h)*ctx->bckPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(bckPassInd_h,
                              ctx->bckPassInd_d,
                              sizeof(*bckPassInd_h)*ctx->bckPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(bckPassInd_h, bckPassInd_h+ctx->bckPassNum_h[0]);

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->bckScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("backward_scores.txt", "w");
        for(int i = 0; i < ctx->bckPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %f\n", bckPassInd_h[i], score_h[bckPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(bckPassInd_h);
#endif

#if 0
        dumpXMXBuf("backward_xmx.txt",
                   ctx->bckPassNum_h[0],
                   ctx->bckPassInd_d,
                   ctx->bckXmxOff_d,
                   ctx->bckXmxBuf_d,
                   stream);
#endif
        CHECK_CUDA(cudaSetDevice(prevDev));

        return;
}
