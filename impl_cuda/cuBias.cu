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
//#include "utils.h"

#include "oprofile.h"
#include "cuFilter.h"
#include "cuBias.h"

#include "cuda_helpers.cuh"

// for std::sort, used to debug
//#include <algorithm>

#define NTHREAD (64)

// one seq per thread; each thread
// will use a local 2x2 dp[][] matrix
// and a local "float t[2][3]" matrix
// as initialized in p7_bg_Create() in p7_bg.c:429
// and updated (the first row) in p7_bg_setLength() in p7_bg.c:189
//
// t: {{           p1,            1.0-p1, 1.0},
//     {1.0/(M/8.0+1), (M/8.0)/(M/8.0+1), 1.0}}
// 
// with M from the current model and p1 = float(seq_len)/float(seq_len+1)
//
// Could be further optimized but the runtime is negligible wrt SSV
__global__ void Bias_k(const int M,
                       const int Kp,
                       const float mu,
                       const float lambda,
                       const double F1,
                       const float *__restrict__ bg_fhmm_eo,
                       const float *__restrict__ bg_fhmm_pi,
                       const long long nseq,
                       const long long *__restrict__ seqIds,
                       const long long *__restrict__ seqOffs,
                       const unsigned char *__restrict__ seqData,
                       const float *__restrict__ msvScore,
                             double *__restrict__ P,
                             float *__restrict__ biasScore,
                             long long *__restrict__ passNum,
                             long long *__restrict__ passInd) {

        const int tidx = threadIdx.x;

        // copy bg_fhmm_eo[][], bg_fhmm_pi[] to shared mem
        extern __shared__ float shFLT[];

        float *shPI = shFLT;                // float [BG_MODEL_M+1]
        float *shEO = shPI + (BG_MODEL_M+1);// float [Kp][BG_MODEL_M]

        for(int i = 0; i < BG_MODEL_M+1; i += blockDim.x) {
                if (i+tidx < BG_MODEL_M+1) {
                        shPI[i+tidx] = bg_fhmm_pi[i+tidx];
                }
        }
        for(int i = 0; i < Kp*BG_MODEL_M; i += blockDim.x) {
                if (i+tidx < Kp*BG_MODEL_M) {
                        shEO[i+tidx] = bg_fhmm_eo[i+tidx];
                }
        }
        __syncthreads();

        const long long tid = ((long long)blockIdx.x)*blockDim.x + threadIdx.x;
        if (tid >= nseq) {
                return;
        }

        const long long seqId = seqIds[tid];
        const int seqLen = seqOffs[seqId+1]-seqOffs[seqId];
        
        const unsigned char *__restrict__ seqPtr = seqData + seqOffs[seqId];

        // p7_bg_SetLength() in p7_bg.c:189
        const float bg_p1 = float(seqLen) / float(seqLen+1);

        float locT[BG_MODEL_M][BG_MODEL_M+1];
        
        locT[0][0] = bg_p1;
        locT[0][1] = 1.0f - bg_p1;
        locT[0][2] = 1.0f;
        
        const float L1 = float(M) / 8.0;
        locT[1][0] = 1.0f / (L1+1.0f);
        locT[1][1] =   L1 / (L1+1.0f);
        locT[1][2] = 1.0f;
#if 0
        if (seqId == 52) {
                printf("L: %d\n", seqLen);
                printf("t:\n");
                for(int i = 0; i < BG_MODEL_M; i++) {
                        for(int j = 0; j < BG_MODEL_M+1; j++) {
                                printf(" %f", locT[i][j]);
                        }
                        printf("\n");
                }
                printf("\n");
        }
#endif
        float dp[BG_MODEL_M];

        float maxv = 0;

        #pragma unroll
        for(int j = 0; j < BG_MODEL_M; j++) {
                dp[j] = shEO[seqPtr[0]*BG_MODEL_M + j] * shPI[j];
                maxv = max(maxv, dp[j]);
        }

        #pragma unroll
        for(int j = 0; j < BG_MODEL_M; j++) {
                dp[j] /= maxv;
        }

        // use log() instead of logf() as in hmmer code
        float logsc = log(maxv);

        //#pragma unroll
        for(int i = 1; i < seqLen; i++) {
                maxv = 0;

                float dp_new[BG_MODEL_M];

                #pragma unroll
                for(int j = 0; j < BG_MODEL_M; j++) {

                        dp_new[j] = 0;

                        #pragma unroll
                        for(int k = 0; k < BG_MODEL_M; k++) {
                                dp_new[j] += dp[k] * locT[k][j];
                        }

                        dp_new[j] *= shEO[seqPtr[i]*BG_MODEL_M + j];
                }
                maxv = max(maxv, max(dp_new[0], dp_new[1]));

                #pragma unroll
                for(int j = 0; j < BG_MODEL_M; j++) {
                        dp[j] = dp_new[j] / maxv;
                }

                logsc += log(maxv);
        }

        float tmp = 0;
        #pragma unroll
        for(int j = 0; j < BG_MODEL_M; j++) {
                tmp += dp[j]*locT[j][BG_MODEL_M];
        }
#if 1
        logsc += log(tmp);

        // p7_bg_FilterScore() in p7_bg.c:534
        logsc += (float)seqLen * logf(bg_p1) + logf(1.0 - bg_p1);
#else
        // despite being semantically equivalent to the above branch,
        // this one produces exactly (up to 10 digits) the same result
        // for the 4246th sequence of uniprot with modes Afi1 [M=133].
        // In the above logsc=0.0200000061, in this one logsc=0.0199999994
        // and since F1=0.02, below the GPU filter does NOT let the
        // sequence pass while the CPU does.
        // Rewriting logsc this way "fixes" the problem (this code is
        // too sensitive to small numerical variations)
        logsc = logsc + log(tmp) + (float)seqLen * logf(bg_p1) + logf(1.0 - bg_p1);
#endif
        // msvScore[], shPI[] and shEO[] identical
        // to CPU versions printf-ing 10 decimal digits


        // p7_Pipeline() in p7_pipeline.c:685
        //
        //p7_bg_FilterScore(bg, sq->dsq, sq->n, &filtersc);
        //seq_score = (usc - filtersc) / eslCONST_LOG2;      // usc is MSV score
        //P = esl_gumbel_surv(seq_score,  om->evparam[p7_MMU],  om->evparam[p7_MLAMBDA]);
        //
        // ...pass seq to Viterbi filter...

        const float seq_score = (msvScore[seqId] - logsc) / CONST_LOG2;
        const double p = esl_gumbel_surv_d(seq_score, mu, lambda);
#if 0
        if (seqId == 4245) {
                printf("P[%lld]: %15.10lf - %15.10lf\n", seqId, p, logsc);
        }
#endif
        if (!(p > F1)) {
                unsigned long long n = atomicAdd((unsigned long long *)passNum, 1);
                passInd[n] = seqId;
                P[n] = p;
        }

        // I could move this into the if above
        // since it only makes sense to save it
        // for seqs that pass the filter but I'll
        // keep if here in order to inspect the
        // computed score for all the seqs coming
        // from MSV
        biasScore[seqId] = logsc;

        return;
}

#define RESCALE_FREQ (32)
__global__ void Bias_test_k(const int M,
                       const int Kp,
                       const float mu,
                       const float lambda,
                       const double F1,
                       const float *__restrict__ bg_fhmm_eo,
                       const float *__restrict__ bg_fhmm_pi,
                       const long long nseq,
                       const long long *__restrict__ seqIds,
                       const long long *__restrict__ seqOffs,
                       const unsigned char *__restrict__ seqData,
                       const float *__restrict__ msvScore,
                             double *__restrict__ P,
                             float *__restrict__ biasScore,
                             long long *__restrict__ passNum,
                             long long *__restrict__ passInd) {

        static_assert(BG_MODEL_M == 2);

        const int tidx = threadIdx.x;

        // copy bg_fhmm_eo[][], bg_fhmm_pi[] to shared mem
        extern __shared__ float shFLT[];

        float *shPI = shFLT;                // float [BG_MODEL_M+1]
        float *shEO = shPI + (BG_MODEL_M+1);// float [Kp][BG_MODEL_M]

        for(int i = 0; i < BG_MODEL_M+1; i += blockDim.x) {
                if (i+tidx < BG_MODEL_M+1) {
                        shPI[i+tidx] = bg_fhmm_pi[i+tidx];
                }
        }
        for(int i = 0; i < Kp*BG_MODEL_M; i += blockDim.x) {
                if (i+tidx < Kp*BG_MODEL_M) {
                        shEO[i+tidx] = bg_fhmm_eo[i+tidx];
                }
        }
        __syncthreads();

        const long long tid = ((long long)blockIdx.x)*blockDim.x + threadIdx.x;
        if (tid >= nseq) {
                return;
        }

        const long long seqId = seqIds[tid];
        const int seqLen = seqOffs[seqId+1]-seqOffs[seqId];
        
        const unsigned char *__restrict__ seqPtr = seqData + seqOffs[seqId];

        // p7_bg_SetLength() in p7_bg.c:189
        const float bg_p1 = float(seqLen) / float(seqLen+1);

        float locT[BG_MODEL_M][BG_MODEL_M+1];
        
        locT[0][0] = bg_p1;
        locT[0][1] = 1.0f - bg_p1;
        locT[0][2] = 1.0f;
        
        const float L1 = float(M) / 8.0;
        locT[1][0] = 1.0f / (L1+1.0f);
        locT[1][1] =   L1 / (L1+1.0f);
        locT[1][2] = 1.0f;
#if 0
        if (seqId == 52) {
                printf("L: %d\n", seqLen);
                printf("t:\n");
                for(int i = 0; i < BG_MODEL_M; i++) {
                        for(int j = 0; j < BG_MODEL_M+1; j++) {
                                printf(" %f", locT[i][j]);
                        }
                        printf("\n");
                }
                printf("\n");
        }
#endif
        float dp[BG_MODEL_M];

        float maxv = 0;
        float scale_accum = 1.0f;

        #pragma unroll
        for(int j = 0; j < BG_MODEL_M; j++) {
                dp[j] = shEO[seqPtr[0]*BG_MODEL_M + j] * shPI[j];
                maxv = max(maxv, dp[j]);
        }

        #pragma unroll
        for(int j = 0; j < BG_MODEL_M; j++) {
                dp[j] /= maxv;
        }

        // use log() instead of logf() as in hmmer code
        float logsc = logf(maxv);

        // with periodic scaling every 32 steps instead each step
        for (int i = 1; i < seqLen; i++) {

                float dp_new[BG_MODEL_M];

                #pragma unroll
                for (int j = 0; j < BG_MODEL_M; j++) {
                        
                        dp_new[j] = 0;

                        #pragma unroll
                        for (int k = 0; k < BG_MODEL_M; k++) {
                                dp_new[j] += dp[k] * locT[k][j];
                        }
                        dp_new[j] *= shEO[seqPtr[i]*BG_MODEL_M + j];
                }
#if 0
                dp[0] = dp_new[0];
                dp[1] = dp_new[1];

                if ((i % RESCALE_FREQ) == 0) {
                        float maxv = max(dp_new[0], dp_new[1]);
                        dp[0] /= maxv;
                        dp[1] /= maxv;
                        logsc += log(maxv);
                }
#else
                maxv = max(dp_new[0], dp_new[1]);
                dp[0] = dp_new[0] / maxv;       // always normalize — same as Bias_k
                dp[1] = dp_new[1] / maxv;                                                                                                                                                          
                scale_accum *= maxv;            // cheap multiply instead of log                                                                                                                  

                if ((i % RESCALE_FREQ) == 0) {                                                                                                                                                     
                        logsc += log(scale_accum);  // expensive log only every N steps
                        scale_accum = 1.0f;                                                                                                                                                        
                }
#endif
        }
#if 0
        if (((seqLen - 1) % RESCALE_FREQ) != 0) {
                maxv = max(dp[0], dp[1]);
                dp[0] /= maxv;
                dp[1] /= maxv;
                logsc += log(maxv);
        }
#else
        if (((seqLen - 1) % RESCALE_FREQ) != 0) {
                if (scale_accum != 1.0f) {
                        logsc += log(scale_accum);
                }
        }
#endif

        float tmp = 0;
        #pragma unroll
        for(int j = 0; j < BG_MODEL_M; j++) {
                tmp += dp[j]*locT[j][BG_MODEL_M];
        }
#if 1
        logsc += log(tmp);

        // p7_bg_FilterScore() in p7_bg.c:534
        logsc += (float)seqLen * logf(bg_p1) + logf(1.0 - bg_p1);
#else
        // despite being semantically equivalent to the above branch,
        // this one produces exactly (up to 10 digits) the same result
        // for the 4246th sequence of uniprot with modes Afi1 [M=133].
        // In the above logsc=0.0200000061, in this one logsc=0.0199999994
        // and since F1=0.02, below the GPU filter does NOT let the
        // sequence pass while the CPU does.
        // Rewriting logsc this way "fixes" the problem (this code is
        // too sensitive to small numerical variations)
        logsc = logsc + log(tmp) + (float)seqLen * logf(bg_p1) + logf(1.0 - bg_p1);
#endif
        // msvScore[], shPI[] and shEO[] identical
        // to CPU versions printf-ing 10 decimal digits


        // p7_Pipeline() in p7_pipeline.c:685
        //
        //p7_bg_FilterScore(bg, sq->dsq, sq->n, &filtersc);
        //seq_score = (usc - filtersc) / eslCONST_LOG2;      // usc is MSV score
        //P = esl_gumbel_surv(seq_score,  om->evparam[p7_MMU],  om->evparam[p7_MLAMBDA]);
        //
        // ...pass seq to Viterbi filter...

        const float seq_score = (msvScore[seqId] - logsc) / CONST_LOG2;
        const double p = esl_gumbel_surv_d(seq_score, mu, lambda);
#if 0
        if (seqId == 4245) {
                printf("P[%lld]: %15.10lf - %15.10lf\n", seqId, p, logsc);
        }
#endif
        if (!(p > F1)) {
                unsigned long long n = atomicAdd((unsigned long long *)passNum, 1);
                passInd[n] = seqId;
                P[n] = p;
        }

        // I could move this into the if above
        // since it only makes sense to save it
        // for seqs that pass the filter but I'll
        // keep if here in order to inspect the
        // computed score for all the seqs coming
        // from MSV
        biasScore[seqId] = logsc;

        return;
}

void cuBiasFilter(cuFilterCtx_t *ctx,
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

        if (ctx->msvPassNum_h[0] > ctx->maxSeqNum) {
                fprintf(stderr,
                        "%s:%d: error, no. of sequences (%lld) larger than "
                        "the maximum supported by context (%lld)\n",
                        __func__, __LINE__, ctx->msvPassNum_h[0], ctx->maxSeqNum);
                exit(EXIT_FAILURE);
        }

        if (!ctx->msvPassNum_h[0]) {
                ctx->biasPassNum_h[0] = 0;
                return;
        }

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(ctx->device));

        CHECK_CUDA(cudaMemsetAsync(ctx->biasPassNum_d, 0, sizeof(*ctx->biasPassNum_d), stream));

        const int nbl = DIV_UP(ctx->msvPassNum_h[0], NTHREAD);
        const int nth = NTHREAD;

        const size_t shmem = sizeof(float)*(BG_MODEL_M+1 + op->Kp*BG_MODEL_M);

        Bias_k<<<nbl, nth, shmem, stream>>>(op->M,
                                            op->Kp,
                                            op->biasMU,
                                            op->biasLAMBDA,
                                            passThres,
                                            op->bg_fhmm_eo_d,
                                            op->bg_fhmm_pi_d,
                                            ctx->msvPassNum_h[0],
                                            ctx->msvPassInd_d,
                                            seqOff_d,
                                            seqBuf_d,
                                            ctx->msvScore_d, // for now we still output it for debug reasons
                                            ctx->P_d,
                                            ctx->biasScore_d, // for now we still output it for debug reasons
                                            ctx->biasPassNum_d,
                                            ctx->biasPassInd_d);
        CHECK_ERROR("Bias_k");

        CHECK_CUDA(cudaMemcpyAsync(ctx->biasPassNum_h,
                                   ctx->biasPassNum_d,
                                   sizeof(*ctx->biasPassNum_h),
                                   cudaMemcpyDeviceToHost,
                                   stream));

        CHECK_CUDA(cudaStreamSynchronize(stream));
#if 0
        thrust::sort_by_key(thrust::cuda::par_nosync.on(stream),
                            ctx->biasPassInd_d,
                            ctx->biasPassInd_d + ctx->biasPassNum_h[0],
                            ctx->P_d,
                            thrust::greater<>());

        CHECK_CUDA(cudaStreamSynchronize(stream));
#endif
#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *biasPassInd_h = (long long *)malloc(sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(biasPassInd_h,
                              ctx->biasPassInd_d,
                              sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(biasPassInd_h, biasPassInd_h+ctx->biasPassNum_h[0]);

        FILE *fp = fopen("passed_bias.txt", "w");
        for(int i = 0; i < ctx->biasPassNum_h[0]; i++) {
                fprintf(fp, "%lld\n", biasPassInd_h[i]);
        }
        fclose(fp);
        free(biasPassInd_h);
#endif
#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *msvPassInd_h = (long long *)malloc(sizeof(*msvPassInd_h)*ctx->msvPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(msvPassInd_h,
                              ctx->msvPassInd_d,
                              sizeof(*msvPassInd_h)*ctx->msvPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(msvPassInd_h, msvPassInd_h+ctx->msvPassNum_h[0]);

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->biasScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("bias_scores.txt", "w");
        for(int i = 0; i < ctx->msvPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %f\n", msvPassInd_h[i], score_h[msvPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(msvPassInd_h);
#endif
#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *biasPassInd_h = (long long *)malloc(sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(biasPassInd_h,
                              ctx->biasPassInd_d,
                              sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(biasPassInd_h, biasPassInd_h+ctx->biasPassNum_h[0]);

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->biasScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("bias_pass_scores.txt", "w");
        for(int i = 0; i < ctx->biasPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %f\n", biasPassInd_h[i], score_h[biasPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(biasPassInd_h);
#endif
#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *biasPassInd_h = (long long *)malloc(sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(biasPassInd_h,
                              ctx->biasPassInd_d,
                              sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        double *P_h = (double *)malloc(sizeof(*P_h)*ctx->biasPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(P_h,
                              ctx->P_d,
                              sizeof(*P_h)*ctx->biasPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->biasScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));
        
        FILE *fp = fopen("bias_pass_scores.txt", "w");
        for(int i = 0; i < ctx->biasPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %lf %f\n", biasPassInd_h[i], P_h[i], score_h[biasPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(biasPassInd_h);
#endif
        CHECK_CUDA(cudaSetDevice(prevDev));
        return;
}

