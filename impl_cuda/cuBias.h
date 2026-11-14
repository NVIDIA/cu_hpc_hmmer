/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __CUBIAS_H__
#define __CUBIAS_H__

#ifdef __cplusplus
extern "C" {
#endif

void cuBiasFilter(cuFilterCtx_t *ctx,
 	         oprofile_t *op,
 	         double passThres,
 	         long long *seqOff_d,
 	         unsigned char *seqBuf_d,
 	         cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
