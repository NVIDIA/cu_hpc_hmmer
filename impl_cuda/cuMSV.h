/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __CUMSV_H__
#define __CUMSV_H__

#ifdef __cplusplus
extern "C" {
#endif

int getBestVsizePerSeq_SSV_k(int M);
int getBestVsizePerSeq_MSV_k(int M);

void cuMSVFilter(cuFilterCtx_t *ctx,
		 oprofile_t *op,
		 double passThres,
		 long long nseq,
		 long long *seqOff_d,
		 unsigned char *seqBuf_d,
		 cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
