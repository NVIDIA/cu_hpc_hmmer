/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __GLOBALS_H__
#define __GLOBALS_H__

#define MIN(x,y) (((x)<(y))?(x):(y))
#define MAX(x,y) (((x)>(y))?(x):(y))

#define DIV_UP(a,b)    (((a)+((b)-1))/(b))

#define MAX_GPU     (256)
#define ALLOC_BLOCK (1024*1024)

#define MAX_STR_LEN (1024)
#define MAX_SEQ_LEN (1024*10)

#endif
