/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __CUBCK_H__
#define __CUBCK_H__

#ifdef __cplusplus
extern "C" {
#endif

void cuBckFilter(cuFilterCtx_t *ctx,
		 oprofile_t *op,
	         long long *offs_d,
		 unsigned char *seqs_d,
		 cudaStream_t stream);

#ifdef __cplusplus
}
#endif

#endif
