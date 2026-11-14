/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __HPC_GLOBALS_H__
#define __HPC_GLOBALS_H__

#include <omp.h>
#include "hmmer.h"

#define MIN(a, b) (((a)<(b))?(a):(b))
#define MAX(a, b) (((a)>(b))?(a):(b))
#define DIV_UP(a,b) (((a)+((b)-1))/(b))

#define ONE_MB (1024*1024)

#define SEQ_PRESIZE (4096)

// MAX_{HMM,SEQ}_READ_TASKS cap the number of OpenMP tasks used to parse an HMM /
// FASTA batch in parallel: a value > 0 is an absolute cap; 0 means a relative cap
// of MAX_{HMM,SEQ}_TASKS_PER_THREAD * omp_get_max_threads(). Either way the count
// is finally clamped to the number of records in the batch.
//
// HMMs are heavy and uneven to parse (up to thousands of lines each), so they
// scale the task count with the core count (0) for load balance; FASTA records
// are tiny and uniform, so a small fixed count (32) is enough and need not
// scale with cores.
#define MAX_HMM_TASKS_PER_THREAD (8)
#define MAX_HMM_READ_TASKS (0)

#define MAX_SEQ_TASKS_PER_THREAD (8)
#define MAX_SEQ_READ_TASKS (32)

#ifdef DBG_TIMINGS
#define DBG_TIME_BEG(id) \
    double _dbg_time_##id = Wtime();

#define DBG_TIME_END(id) \
    _dbg_time_##id = Wtime() - _dbg_time_##id; \
    printf("%s [%s] time: %lf\n", __func__, #id, _dbg_time_##id);
#else
#define DBG_TIME_BEG(id)
#define DBG_TIME_END(id)
#endif

#if CUDART_VERSION < 13000
#define cudaMemAdvise         cudaMemAdvise_v2
#define cudaMemPrefetchAsync  cudaMemPrefetchAsync_v2
#endif

static inline void swap_int(int *a, int *b) {

        int tmp = a[0];
        a[0] = b[0];
        b[0] = tmp;

        return;
}

static inline void swap_ptr(void **a, void **b) {

        void *tmp = a[0];
        a[0] = b[0];
        b[0] = tmp;

        return;
}

/* hmmBuffer_t
 * One query HMM in its runtime form: the optimized profile <om> and its
 * background <bg>, plus a stats-only <pli> pipeline and a <th> tophits list used
 * to merge per-worker results. readHmmStream() fills a batch of these.
 * 
 * Since more than one module use this struct, it's defined here
 */
typedef struct {

        P7_BG *bg;
        P7_PIPELINE *pli;
        P7_TOPHITS *th;
        P7_OPROFILE *om;

        omp_lock_t merge_lock;

} hmmBuffer_t;


#endif
