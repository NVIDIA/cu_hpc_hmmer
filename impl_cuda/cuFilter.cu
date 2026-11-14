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

cuFilterCtx_t *cuFilterCreateCtx(int device, long long maxSeqNum) {

        if (!maxSeqNum) {
                return NULL;
        }
        
        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(device));

        cuFilterCtx_t *ctx = (cuFilterCtx_t *)malloc(sizeof(*ctx));
        if (!ctx) {
                fprintf(stderr,
                        "%s:%d: error, cannot allocate %zu bytes!\n",
                        __func__, __LINE__, sizeof(*ctx));
                exit(EXIT_FAILURE);
        }
        memset(ctx, 0, sizeof(*ctx));

        ctx->device = device;
        ctx->maxSeqNum = maxSeqNum;

        CHECK_CUDA(cudaMallocHost(&ctx->ssvFailNum_h, sizeof(*ctx->ssvFailNum_h)));

        CHECK_CUDA(cudaMalloc(&ctx->ssvFailNum_d, sizeof(*ctx->ssvFailNum_d)));
        CHECK_CUDA(cudaMalloc(&ctx->ssvFailInd_d, sizeof(*ctx->ssvFailInd_d)*maxSeqNum));

        CHECK_CUDA(cudaMalloc(&ctx->ssvSeqMaxE_d, sizeof(*ctx->ssvSeqMaxE_d)*maxSeqNum));

        CHECK_CUDA(cudaMalloc(&ctx->P_d, sizeof(*ctx->P_d)*maxSeqNum));

        CHECK_CUDA(cudaMalloc(&ctx->msvScore_d, sizeof(*ctx->msvScore_d)*maxSeqNum));
        CHECK_CUDA(cudaMalloc(&ctx->biasScore_d, sizeof(*ctx->biasScore_d)*maxSeqNum));
        CHECK_CUDA(cudaMalloc(&ctx->vitScore_d, sizeof(*ctx->vitScore_d)*maxSeqNum));
        CHECK_CUDA(cudaMalloc(&ctx->fwdScore_d, sizeof(*ctx->fwdScore_d)*maxSeqNum));
        CHECK_CUDA(cudaMalloc(&ctx->bckScore_d, sizeof(*ctx->bckScore_d)*maxSeqNum));

        // let's allocate the XMX buffers
        CHECK_CUDA(cudaMalloc(&ctx->fwdPassSrc_d, sizeof(*ctx->fwdPassSrc_d)*maxSeqNum));

        CHECK_CUDA(cudaMalloc(&ctx->fwdXmxOff_d, sizeof(*ctx->fwdXmxOff_d)*(maxSeqNum+1)));
        CHECK_CUDA(cudaMalloc(&ctx->bckXmxOff_d, sizeof(*ctx->bckXmxOff_d)*(maxSeqNum+1)));

        long long initNumSeq = MAX(1, (maxSeqNum*5) / 100);
        ctx->xmxBufLen = initNumSeq*(100+1)*P7X_NXCELLS; // pre-allocate xmxBufLen large enough for
                                                         // 5% of maxSeqNum each with a length of 100

        CHECK_CUDA(cudaMalloc(&ctx->fwdXmxBuf_d, sizeof(*ctx->fwdXmxBuf_d)*ctx->xmxBufLen));
        CHECK_CUDA(cudaMalloc(&ctx->bckXmxBuf_d, sizeof(*ctx->bckXmxBuf_d)*ctx->xmxBufLen));
        CHECK_CUDA(cudaMalloc(&ctx->bckHasOwnScale_d, sizeof(*ctx->bckHasOwnScale_d)*ctx->xmxBufLen));
#if 0
        CHECK_CUDA(cudaMalloc(&ctx->seqNum0_d, sizeof(*ctx->seqNum0_d)*maxSeqNum));
        CHECK_CUDA(cudaMalloc(&ctx->seqInd0_d, sizeof(*ctx->seqInd0_d)*maxSeqNum));

        CHECK_CUDA(cudaMalloc(&ctx->seqNum1_d, sizeof(*ctx->seqNum1_d)*maxSeqNum));
        CHECK_CUDA(cudaMalloc(&ctx->seqInd1_d, sizeof(*ctx->seqInd1_d)*maxSeqNum));

        ctx->msvPassNum_d = ctx->seqNum0_d;
        ctx->msvPassInd_d = ctx->seqInd0_d;

        ctx->biasPassNum_d = ctx->seqNum1_d;
        ctx->biasPassInd_d = ctx->seqInd1_d;

        ctx->vitPassNum_d = ctx->seqNum0_d;
        ctx->vitPassInd_d = ctx->seqInd0_d;

        ctx->fwdPassNum_d = ctx->seqNum1_d;
        ctx->fwdPassInd_d = ctx->seqInd1_d;

        ctx->bckPassNum_d = ctx->seqNum0_d;
        ctx->bckPassInd_d = ctx->seqInd0_d;
#else
        CHECK_CUDA(cudaMallocHost(&ctx->msvPassNum_h, sizeof(*ctx->msvPassNum_h))); 
        CHECK_CUDA(cudaMalloc(&ctx->msvPassNum_d, sizeof(*ctx->msvPassNum_d))); 
        CHECK_CUDA(cudaMalloc(&ctx->msvPassInd_d, sizeof(*ctx->msvPassInd_d)*maxSeqNum));

        CHECK_CUDA(cudaMallocHost(&ctx->biasPassNum_h, sizeof(*ctx->biasPassNum_h)));
        CHECK_CUDA(cudaMalloc(&ctx->biasPassNum_d, sizeof(*ctx->biasPassNum_d)));
        CHECK_CUDA(cudaMalloc(&ctx->biasPassInd_d, sizeof(*ctx->biasPassInd_d)*maxSeqNum));
        
        CHECK_CUDA(cudaMallocHost(&ctx->vitPassNum_h, sizeof(*ctx->vitPassNum_h)));
        CHECK_CUDA(cudaMalloc(&ctx->vitPassNum_d, sizeof(*ctx->vitPassNum_d)));
        CHECK_CUDA(cudaMalloc(&ctx->vitPassInd_d, sizeof(*ctx->vitPassInd_d)*maxSeqNum));

        CHECK_CUDA(cudaMallocHost(&ctx->fwdPassNum_h, sizeof(*ctx->fwdPassNum_h)));
        CHECK_CUDA(cudaMalloc(&ctx->fwdPassNum_d, sizeof(*ctx->fwdPassNum_d)));
        CHECK_CUDA(cudaMalloc(&ctx->fwdPassInd_d, sizeof(*ctx->fwdPassInd_d)*maxSeqNum));
        CHECK_CUDA(cudaMalloc(&ctx->fwdPassScr_d, sizeof(*ctx->fwdPassScr_d)*maxSeqNum));

        CHECK_CUDA(cudaMallocHost(&ctx->bckPassNum_h, sizeof(*ctx->bckPassNum_h)));
        CHECK_CUDA(cudaMalloc(&ctx->bckPassNum_d, sizeof(*ctx->bckPassNum_d)));
        CHECK_CUDA(cudaMalloc(&ctx->bckPassInd_d, sizeof(*ctx->bckPassInd_d)*maxSeqNum));
#endif
        CHECK_CUDA(cudaSetDevice(prevDev));

        return ctx;
}

void cuFilterDestroyCtx(cuFilterCtx_t *ctx) {

        if (!ctx) {
                return;
        }

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(ctx->device));

        if (ctx->ssvFailNum_h) CHECK_CUDA(cudaFreeHost(ctx->ssvFailNum_h));
        
        if (ctx->ssvFailNum_d) CHECK_CUDA(cudaFree(ctx->ssvFailNum_d));
        if (ctx->ssvFailInd_d) CHECK_CUDA(cudaFree(ctx->ssvFailInd_d));
        if (ctx->ssvSeqMaxE_d) CHECK_CUDA(cudaFree(ctx->ssvSeqMaxE_d));
        
        if (ctx->P_d)  CHECK_CUDA(cudaFree(ctx->P_d));

        if (ctx->msvScore_d)  CHECK_CUDA(cudaFree(ctx->msvScore_d));
        if (ctx->biasScore_d)  CHECK_CUDA(cudaFree(ctx->biasScore_d));
        if (ctx->vitScore_d)  CHECK_CUDA(cudaFree(ctx->vitScore_d));
        if (ctx->fwdScore_d)  CHECK_CUDA(cudaFree(ctx->fwdScore_d));
        if (ctx->bckScore_d)  CHECK_CUDA(cudaFree(ctx->bckScore_d));
#if 0
        if (ctx->seqNum0_d) CHECK_CUDA(cudaFree(ctx->seqNum0_d));
        if (ctx->seqInd0_d) CHECK_CUDA(cudaFree(ctx->seqInd0_d));

        if (ctx->seqNum1_d) CHECK_CUDA(cudaFree(ctx->seqNum1_d));
        if (ctx->seqInd1_d) CHECK_CUDA(cudaFree(ctx->seqInd1_d));
#else
        if (ctx->msvPassNum_h) CHECK_CUDA(cudaFreeHost(ctx->msvPassNum_h)); 
        if (ctx->msvPassNum_d) CHECK_CUDA(cudaFree(ctx->msvPassNum_d)); 
        if (ctx->msvPassInd_d) CHECK_CUDA(cudaFree(ctx->msvPassInd_d));
        
        if (ctx->biasPassNum_h) CHECK_CUDA(cudaFreeHost(ctx->biasPassNum_h));
        if (ctx->biasPassNum_d) CHECK_CUDA(cudaFree(ctx->biasPassNum_d));
        if (ctx->biasPassInd_d) CHECK_CUDA(cudaFree(ctx->biasPassInd_d));
        
        if (ctx->vitPassNum_h) CHECK_CUDA(cudaFreeHost(ctx->vitPassNum_h));
        if (ctx->vitPassNum_d) CHECK_CUDA(cudaFree(ctx->vitPassNum_d));
        if (ctx->vitPassInd_d) CHECK_CUDA(cudaFree(ctx->vitPassInd_d));

        if (ctx->fwdPassNum_h) CHECK_CUDA(cudaFreeHost(ctx->fwdPassNum_h));
        if (ctx->fwdPassNum_d) CHECK_CUDA(cudaFree(ctx->fwdPassNum_d));
        if (ctx->fwdPassInd_d) CHECK_CUDA(cudaFree(ctx->fwdPassInd_d));
        if (ctx->fwdPassScr_d) CHECK_CUDA(cudaFree(ctx->fwdPassScr_d));
        
        if (ctx->bckPassNum_h) CHECK_CUDA(cudaFreeHost(ctx->bckPassNum_h));
        if (ctx->bckPassNum_d) CHECK_CUDA(cudaFree(ctx->bckPassNum_d));
        if (ctx->bckPassInd_d) CHECK_CUDA(cudaFree(ctx->bckPassInd_d));
#endif        
        if (ctx->fwdPassSrc_d) CHECK_CUDA(cudaFree(ctx->fwdPassSrc_d));

        if (ctx->fwdXmxOff_d) CHECK_CUDA(cudaFree(ctx->fwdXmxOff_d));
        if (ctx->bckXmxOff_d) CHECK_CUDA(cudaFree(ctx->bckXmxOff_d));

        if (ctx->fwdXmxBuf_d) CHECK_CUDA(cudaFree(ctx->fwdXmxBuf_d));
        if (ctx->bckXmxBuf_d) CHECK_CUDA(cudaFree(ctx->bckXmxBuf_d));
        
        if (ctx->bckHasOwnScale_d) CHECK_CUDA(cudaFree(ctx->bckHasOwnScale_d));

        CHECK_CUDA(cudaSetDevice(prevDev));

        free(ctx);

        return;
}
