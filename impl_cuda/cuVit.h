/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __CUVIT_H__
#define __CUVIT_H__

#ifdef __cplusplus
extern "C" {
#endif

int getBestNthPerSeq_Vit_k(int M);

void cuVitFilter(cuFilterCtx_t *ctx,
 	         oprofile_t *op,
 	         double passThres,
 	         long long *seqOff_d,
 	         unsigned char *seqs_d,
 	         cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
