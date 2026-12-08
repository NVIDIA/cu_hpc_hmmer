/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>
#include <nvml.h>

#include "cudamacro.h"
#include "oprofile.h"
#include "utils.h"
#include "hpc_globals.h"
#include "cu_hpc_utils.h"

// gpu-discovery functions

/* checks that --gpu-list argument is well formed
   (comma-separated non-empty digit runs) */
static int gpulist_wellformed(const char *s) {

        if (!s || !*s) {
                return 0;
        }

        int len = 0;
        for (const char *t = s; ; t++) {
                if (*t == ',' || *t == '\0') {
                        if (len == 0) {
                                /* empty field: leading/trailing/double comma */
                                return 0;
                        }
                        len = 0;
                        if (*t == '\0') {
                                break;
                        }
                } else {
                        if (isdigit(*t)) len++;
                        else return 0; /* non-digit (incl. spaces, '-') */
                }
        }

        // valid string
        return 1;
}

static int getDeviceCountNVML() {

        unsigned int n = 0;

        if (nvmlInit_v2() != NVML_SUCCESS) {
                p7_Fail("nvml error, could not determine GPU count\n");
        }

        nvmlDeviceGetCount_v2(&n);
        nvmlShutdown();

        return (int)n;
}

int getGpuList(ESL_GETOPTS *go, int **list) {

        int      ndev = esl_opt_GetInteger(go, "--ngpu");
        int     devId = esl_opt_GetInteger(go, "--gpu");
        char *gpuList = esl_opt_GetString(go, "--gpu-list");

        // We cannot use cudaGetDeviceCount() here because it
        // initializes the CUDA runtime and captures the value of
        // CUDA_VISIBLE_DEVICES. As a result, the runtime would ignore
        // the value explicitly set after the call to getGpuList()
        // in main().
        int totDev = getDeviceCountNVML();

        // if "--gpu-list" is not specified, used "--ngpu" devices from "--gpu"
        // wrapping around the total number of GPUs found on the system;
        // if "--gpu-list" is specified, use the GPUs provided in the argument,
        // in that order, and ignore --gpu" and "--ngpu" options.
        int *devs = NULL;
        if (!gpuList || !gpuList[0]) {
                if (totDev < ndev) {
                        p7_Fail("--ngpu '%d': only %d device(s) available!\n", ndev, totDev);
                }

                devs = (int *)Malloc(sizeof(*devs)*ndev);
                for(int i = 0; i < ndev; i++) {
                        devs[i] = (devId+i) % totDev;
                }
        } else {
                if (!gpulist_wellformed(gpuList)) {
                          p7_Fail("--gpu-list '%s' is malformed: expected comma-separated "
                                  "non-negative GPU indices, e.g. 0,1,2\n", gpuList);
                }

                // copy list string, strtok will modify it
                gpuList = strdup(gpuList);

                ndev = 1;
                for(char *t = gpuList; *t; t++) {
                        ndev += (*t == ',');
                }

                devs = (int *)Malloc(sizeof(*devs)*ndev);

                ndev = 0;

                char *tok = strtok(gpuList, ",");
                while(tok) {
                        int d = atoi(tok);
                        if (d < 0 || d >= totDev) {
                                p7_Fail("--gpu-list: device %d out of range [0,%d)\n", d, totDev);
                        }
                        devs[ndev++] = d;
                        tok = strtok(NULL, ",");
                }

                free(gpuList);
        }

        list[0] = devs;
        return ndev;
}

// HMM-related functions

cudaHmmData_t *getCudaHmmbuf(int hmm_buffer_len) {

        cudaHmmData_t *cuhmms = (cudaHmmData_t *)Malloc(sizeof(*cuhmms));

        cuhmms->tothmm = hmm_buffer_len;

        cuhmms->cuOP_h = (oprofile_t *)Malloc(sizeof(*cuhmms->cuOP_h)*hmm_buffer_len);
        memset(cuhmms->cuOP_h, 0, sizeof(*cuhmms->cuOP_h)*hmm_buffer_len);

        cuhmms->offs = (size_t *)Malloc(sizeof(*cuhmms->offs)*hmm_buffer_len);
        memset(cuhmms->offs, 0, sizeof(*cuhmms->offs)*hmm_buffer_len);

        cuhmms->memptr_h = NULL;
        cuhmms->alloc_size = 0;

        return cuhmms;
}

void destroyCudaHmmbuf(cudaHmmData_t *cuhmms) {

        if (!cuhmms) {
                return;
        }

        for(int i = 0; i < cuhmms->tothmm; i++) {
                optProfileDestroyHost(cuhmms->cuOP_h+i);
        }
        free(cuhmms->cuOP_h);

        free(cuhmms->offs);

        if (cuhmms->memptr_h) {
                CHECK_CUDA(cudaFreeHost(cuhmms->memptr_h));
        }
        free(cuhmms);

        return;
}

static int hmmCmpLT(const void *a, const void *b) {

        hmmBuffer_t **ha = (hmmBuffer_t **)a;
        hmmBuffer_t **hb = (hmmBuffer_t **)b;

        if (ha[0]->om->M < hb[0]->om->M) return -1;
        if (ha[0]->om->M > hb[0]->om->M) return  1;
        return 0;
}

static int hmmCmpGT(const void *a, const void *b) {

        hmmBuffer_t **ha = (hmmBuffer_t **)a;
        hmmBuffer_t **hb = (hmmBuffer_t **)b;

        if (ha[0]->om->M > hb[0]->om->M) return -1;
        if (ha[0]->om->M < hb[0]->om->M) return  1;
        return 0;
}

void sortHmm(sortDir_t dir, int n, hmmBuffer_t **hmms) {

        if (n > 0) {
                qsort(hmms, n, sizeof(*hmms), (dir == SORT_DESC) ? hmmCmpGT : hmmCmpLT);
#if 0
                for(int i = 0; i < n; i++) {
                        printf("hmms[%d]->n: %d\n", i, hmms[i]->om->M);
                }
#endif
        }
        return;
}

void hmm_buffer_convert(int nhmm, hmmBuffer_t **hmms, cudaHmmData_t *cuhmms) {

        PUSH_RANGE(__func__, NVTX_CYAN);

        if (!nhmm) {
                return;
        }

        #pragma omp taskloop
        for(int i = 0; i < nhmm; i++) {
                optProfile_from_p7Opt_getSize(hmms[i]->om, cuhmms->cuOP_h+i);
                cuhmms->offs[i] = cuhmms->cuOP_h[i].totalMem_sz;
        }

        size_t memsize = cuhmms->offs[0];
        cuhmms->offs[0] = 0;
        for(int i = 1; i < nhmm; i++) {
                size_t tmp = cuhmms->offs[i];
                cuhmms->offs[i] = memsize;
                memsize += tmp;
        }

        if (memsize > cuhmms->alloc_size) {
                //printf("realloc'ing pinned mem pointed by cuhmms->memptr_h from %zu bytes to %zu bytes\n", cuhmms->alloc_size, memsize*2);
                CHECK_CUDA(cudaFreeHost(cuhmms->memptr_h));

                cuhmms->alloc_size = memsize*2;
                CHECK_CUDA(cudaMallocHost((void **)&cuhmms->memptr_h, cuhmms->alloc_size));
        }

        #pragma omp taskloop
        for(int i = 0; i < nhmm; i++) {
                optProfile_from_p7Opt_convert_extmem(hmms[i]->om, cuhmms->cuOP_h+i, cuhmms->memptr_h + cuhmms->offs[i]);
        }

        POP_RANGE;
        return;
}

// sequence-related functions

static int seqCmpLT(const void *a, const void *b) {

        ESL_SQ **sa = (ESL_SQ **)a;
        ESL_SQ **sb = (ESL_SQ **)b;

        if (sa[0]->n < sb[0]->n) return -1;
        if (sa[0]->n > sb[0]->n) return  1;
        return 0;
}

static int seqCmpGT(const void *a, const void *b) {

        ESL_SQ **sa = (ESL_SQ **)a;
        ESL_SQ **sb = (ESL_SQ **)b;

        if (sa[0]->n > sb[0]->n) return -1;
        if (sa[0]->n < sb[0]->n) return  1;
        return 0;
}

void sortSeq(sortDir_t dir, int n, ESL_SQ **seqs) {

        if (n > 0) {
                qsort(seqs, n, sizeof(*seqs), (dir == SORT_DESC) ? seqCmpGT : seqCmpLT);
#if 0
                for(int i = 0; i < n; i++) {
                        printf("seqs[%d]->n: %lld\n", i, seqs[i]->n);
                }
#endif
        }
        return;
}

void seq_buffer_concat(int nseq, long long totlen, ESL_SQ **seqs, cudaSeqData_t *cuseqs) {

        PUSH_RANGE(__func__, NVTX_RED);

        if (!nseq) {
                return;
        }
        /* totlen==0 (all-empty batch) still needs seqOff_m[0..nseq]=0 set below */

        if (totlen > cuseqs->seqBuf_alloc) {

                // the location argument is ignored for the advice cudaMemAdviseSetReadMostly
                struct cudaMemLocation loc = {.type = cudaMemLocationTypeDevice, .id = 0};

                CHECK_CUDA(cudaFree(cuseqs->seqBuf_m));
                cuseqs->seqBuf_alloc = totlen + totlen/10;
                CHECK_CUDA(cudaMallocManaged((void **)&cuseqs->seqBuf_m, cuseqs->seqBuf_alloc, cudaMemAttachGlobal));
                CHECK_CUDA(cudaMemAdvise(cuseqs->seqBuf_m, cuseqs->seqBuf_alloc, cudaMemAdviseSetReadMostly, loc));
        }

        long long accm = seqs[0]->n;
        cuseqs->seqOff_m[0] = 0;
        for(int i = 1; i < nseq; i++) {
                long long tmp = seqs[i]->n;
                cuseqs->seqOff_m[i] = accm;
                accm += tmp;
        }
        cuseqs->seqOff_m[nseq] = accm;

        int ntask = MAX_SEQ_READ_TASKS;
        if (ntask == 0) {
                ntask = MIN(nseq, MAX_SEQ_TASKS_PER_THREAD*omp_get_max_threads());
        }
        ntask = MIN(ntask, nseq);

        #pragma omp taskloop num_tasks(ntask)
        for(int i = 0; i < nseq; i++) {
                memcpy(cuseqs->seqBuf_m + cuseqs->seqOff_m[i],
                       seqs[i]->dsq+1,
                       sizeof(*cuseqs->seqBuf_m)*seqs[i]->n);
        }

        if (cuseqs->seqOff_m[nseq] != totlen) {
                p7_Fail("%s:%d: error on expected total seqs length!\n", __FILE__, __LINE__);
        }

        cuseqs->seqBuf_size = sizeof(*cuseqs->seqBuf_m)*totlen;

        // this is a "best effort" prefetch, neither the thread executing this
        // function nor the ones executing process_seqs() (where cuseqs->seqOff_m and cuseqs->seqBuf_m will be used)
        //  will synchronize on these fetches
        for(int i = 0; i < cuseqs->ndev; i++) {
                struct cudaMemLocation loc = {.type = cudaMemLocationTypeDevice, .id = cuseqs->devs[i]};

                CHECK_CUDA(cudaMemPrefetchAsync(cuseqs->seqOff_m, sizeof(*cuseqs->seqOff_m)*(nseq+1), loc, 0, cuseqs->stream[i]));
                CHECK_CUDA(cudaMemPrefetchAsync(cuseqs->seqBuf_m,                cuseqs->seqBuf_size, loc, 0, cuseqs->stream[i]));
        }

        POP_RANGE;

        return;
}

cudaSeqData_t *getCudaSeqbuf(int ndev, int *devs, int seq_buffer_len, int seq_len_avg_estimate) {

        cudaSeqData_t *cuseqs = (cudaSeqData_t *)Malloc(sizeof(*cuseqs));

        memset(cuseqs, 0, sizeof(*cuseqs));

        // We're called from an OpenMP task, so the current device is whatever the
        // pool thread happened to leave set. The managed allocations below don't
        // care (cudaMemAttachGlobal commits no pages here; they're populated on
        // first touch and migrate on demand), but pin it anyway so this function
        // doesn't depend on the caller's state.
        CHECK_CUDA(cudaSetDevice(devs[0]));

        // the location argument is ignored for the advice cudaMemAdviseSetReadMostly
        struct cudaMemLocation loc = {.type = cudaMemLocationTypeDevice, .id = 0};

        size_t seqOff_sz = sizeof(*cuseqs->seqOff_m)*((size_t)seq_buffer_len+1);

        CHECK_CUDA(cudaMallocManaged((void **)&cuseqs->seqOff_m, seqOff_sz, cudaMemAttachGlobal));
        CHECK_CUDA(cudaMemAdvise(cuseqs->seqOff_m, seqOff_sz, cudaMemAdviseSetReadMostly, loc));

        cuseqs->seqBuf_alloc = sizeof(*cuseqs->seqBuf_m)*seq_buffer_len*seq_len_avg_estimate;

        CHECK_CUDA(cudaMallocManaged((void **)&cuseqs->seqBuf_m, cuseqs->seqBuf_alloc, cudaMemAttachGlobal));
        CHECK_CUDA(cudaMemAdvise(cuseqs->seqBuf_m, cuseqs->seqBuf_alloc, cudaMemAdviseSetReadMostly, loc));

        cuseqs->ndev = ndev;
        cuseqs->devs = (int *)Malloc(sizeof(*cuseqs->devs)*ndev);
        memcpy(cuseqs->devs, devs, sizeof(*cuseqs->devs)*ndev);

        cuseqs->stream = (cudaStream_t *)Malloc(sizeof(*cuseqs->stream)*ndev);
        for(int i = 0; i < ndev; i++) {
                CHECK_CUDA(cudaSetDevice(devs[i]));
                CHECK_CUDA(cudaStreamCreate(cuseqs->stream+i));
        }

        return cuseqs;
}

void destroyCudaSeqbuf(cudaSeqData_t *cuseqs) {

        if (!cuseqs) {
                return;
        }

        CHECK_CUDA(cudaFree(cuseqs->seqOff_m));
        CHECK_CUDA(cudaFree(cuseqs->seqBuf_m));

        free(cuseqs->devs);
        for(int i = 0; i < cuseqs->ndev; i++) {
                CHECK_CUDA(cudaStreamDestroy(cuseqs->stream[i]));
        }
        free(cuseqs->stream);

        free(cuseqs);
        return;
}

