/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __CU_HPC_UTILS_H__
#define __CU_HPC_UTILS_H__

#include "oprofile.h"    /* oprofile_t, + cuda_runtime.h, + hmmer.h (ESL_*, P7_*) */
#include "hpc_globals.h" /* hmmBuffer_t */

typedef enum {
        SORT_ASC = 0,
        SORT_DESC
} sortDir_t;

typedef struct {

        int tothmm;
        oprofile_t *cuOP_h;

        size_t *offs;

        // global pinned memory
        size_t alloc_size;
        unsigned char *memptr_h;

} cudaHmmData_t;

// constains serialized data from
// sequences in a buffer
typedef struct {

        // allocated in pinned memeory to
        // speedup H2D transfers
        long long     *seqOff_m;
        unsigned char *seqBuf_m;

        size_t seqBuf_size;
        size_t seqBuf_alloc;

        int ndev;
        int *devs;
        cudaStream_t *stream;

} cudaSeqData_t;

#ifdef __cplusplus
extern "C" {
#endif

/* getGpuList()
 * Decide which GPUs to use and return how many. With --gpu-list, uses the listed
 * device indices in order (ignoring --gpu/--ngpu); otherwise takes --ngpu devices
 * starting at --gpu, wrapping around the device count reported by NVML. The chosen
 * indices are returned in a freshly malloc'd array via <*list>.
 */
int getGpuList(ESL_GETOPTS *go, int **list);

/* getCudaSeqbuf()
 * Allocate a cudaSeqData_t sized for up to <seq_buffer_len> sequences averaging
 * <seq_len_avg_estimate> residues: managed offset/residue buffers (advised
 * read-mostly), a copy of the <ndev> device indices <devs>, and one CUDA stream
 * per device. Free with destroyCudaSeqbuf().
 */
cudaSeqData_t *getCudaSeqbuf(int ndev, int *devs, int seq_buffer_len, int seq_len_avg_estimate);

/* destroyCudaSeqbuf()
 * Release <cuseqs>: free the managed buffers, destroy the per-device streams, and
 * free the device list and the cudaSeqData_t itself.
 */
void destroyCudaSeqbuf(cudaSeqData_t *cuseqs);

/* sortSeq()
 * Sort the first <n> sequences in <seqs> in place by residue length, ascending
 * (SORT_ASC) or descending (SORT_DESC) -- used to group similar-length sequences
 * for balanced GPU work.
 */
void sortSeq(sortDir_t dir, int n, ESL_SQ **seqs);

/* seq_buffer_concat()
 * Serialize the <nseq> digital sequences in <seqs> (aggregate residue length
 * <totlen>) into <cuseqs>'s residue buffer with per-sequence offsets, growing the
 * allocation if <totlen> exceeds it, then prefetch the data to each device. The
 * copy runs in parallel over OpenMP tasks.
 */
void seq_buffer_concat(int nseq, long long totlen, ESL_SQ **seqs, cudaSeqData_t *cuseqs);

/* getCudaHmmbuf()
 * Allocate a cudaHmmData_t for up to <hmm_buffer_len> optimized profiles (the
 * host-side <cuOP_h> array and its offset table); the shared pinned profile
 * memory <memptr_h> is allocated lazily by hmm_buffer_convert(). Free with
 * destroyCudaHmmbuf().
 */
cudaHmmData_t *getCudaHmmbuf(int hmm_buffer_len);

/* destroyCudaHmmbuf()
 * Release <cuhmms>'s contents: destroy each host optimized profile, free the offset
 * table, and free the pinned profile memory <memptr_h> if allocated. (Does not
 * free the cudaHmmData_t itself.)
 */
void destroyCudaHmmbuf(cudaHmmData_t *cuhmms);

/* sortHmm()
 * Sort the first <n> HMM buffers in <hmms> in place by model length (om->M),
 * ascending (SORT_ASC) or descending (SORT_DESC).
 */
void sortHmm(sortDir_t dir, int n, hmmBuffer_t **hmms);

/* hmm_buffer_convert()
 * Convert the <nhmm> optimized profiles referenced by <hmms> into the GPU layout in
 * <cuhmms>: size each profile and compute its packed offset, (re)grow the shared
 * pinned buffer <cuhmms->memptr_h> if needed, and serialize every profile into it.
 * Runs in parallel over OpenMP tasks.
 */
void hmm_buffer_convert(int nhmm, hmmBuffer_t **hmms, cudaHmmData_t *cuhmms);

#ifdef __cplusplus
}
#endif

#endif
