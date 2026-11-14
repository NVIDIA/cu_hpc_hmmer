/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <omp.h>
#include <cuda_runtime.h>

#include "oprofile.h"
#include "cu_slot.h"
#include "utils.h"
#include "cudamacro.h"
#include "numa_helpers.h"

#define MAX(a, b) (((a)>(b))?(a):(b))

static void setSlotInfo(int node, int dev,
                        int seq_buffer_len,
                        int seq_len_alloc_size,
                        int dev_oprofile_size,
                        slotInfo_t *info) {

	CHECK_CUDA(cudaSetDevice(dev));

	info->dev = dev;
        info->numa_node = node;

        // force all upcoming mmap allocations to target this slot's NUMA node
        if (node >= 0) {
                set_numa_bind(node);
        }

	CHECK_CUDA(cudaStreamCreate(&info->stream));

        // no need to "first touch" pinned allocations below

        // this allocates device memory
	info->ctx = cuFilterCreateCtx(dev, seq_buffer_len);

	CHECK_CUDA(cudaMallocHost((void **)&info->xmxOff_h, sizeof(*info->xmxOff_h)*(seq_buffer_len+1)));

	// pre-allocate xmxBufLen large enough for
	// 5% of seq_buffer_len each with a length of INITIAL_SEQLEN_ALLOC_SIZE
	int initNumSeq = MAX(1, ((seq_buffer_len*5) / 100));
	info->xmxBuf_alloc = sizeof(*info->fwdXmxBuf_h)*
			      initNumSeq*
			      (seq_len_alloc_size+1)*
			      p7X_NXCELLS;

	CHECK_CUDA(cudaMallocHost((void **)&info->fwdXmxBuf_h, info->xmxBuf_alloc));
	CHECK_CUDA(cudaMallocHost((void **)&info->bckXmxBuf_h, info->xmxBuf_alloc));

	// some backward xmx buffers use own scale
	CHECK_CUDA(cudaMallocHost((void **)&info->bckHasOwnScale_h, sizeof(*info->bckHasOwnScale_h)*seq_buffer_len));

	CHECK_CUDA(cudaMallocHost((void **)&info->fwdPassInd_h, sizeof(*info->fwdPassInd_h)*seq_buffer_len));
	CHECK_CUDA(cudaMallocHost((void **)&info->fwdPassScr_h, sizeof(*info->fwdPassScr_h)*seq_buffer_len));

	info->cuOP_d = (oprofile_t *)Malloc(sizeof(*info->cuOP_d));
	memset(info->cuOP_d, 0, sizeof(*info->cuOP_d));
        
        // this allocates device memory
	optProfileDev_SetEmpty(dev, dev_oprofile_size, info->cuOP_d);
#if 0
	printf("Allocated %zu bytes of pinned memory\n",
		sizeof(*info->xmxOff_h)*(seq_buffer_len+1) +
		info->xmxBuf_alloc*2 +
		sizeof(*info->bckHasOwnScale_h)*seq_buffer_len +
		sizeof(*info->fwdPassInd_h)*seq_buffer_len*2);
#endif

        // reset the policy so the master thread doesn't stay bound forever
        if (node >= 0) {
                reset_numa_policy();        
        }

	return;
}

static void destroySlotInfo(slotInfo_t *info) {

	CHECK_CUDA(cudaSetDevice(info->dev));

	CHECK_CUDA(cudaStreamDestroy(info->stream));

	cuFilterDestroyCtx(info->ctx);

	CHECK_CUDA(cudaFreeHost(info->xmxOff_h));

	CHECK_CUDA(cudaFreeHost(info->fwdXmxBuf_h));
	CHECK_CUDA(cudaFreeHost(info->bckXmxBuf_h));

	CHECK_CUDA(cudaFreeHost(info->bckHasOwnScale_h));

	CHECK_CUDA(cudaFreeHost(info->fwdPassInd_h));
	CHECK_CUDA(cudaFreeHost(info->fwdPassScr_h));

	optProfileDestroyDev(info->cuOP_d);
        free(info->cuOP_d);

	return;
}

slotPool_t *slotPoolCreate(int ndev, int *devs, int nstream,  
                           int seq_buffer_len,
                           int init_seq_len_alloc_size,
                           int init_dev_oprofile_size) {

        if (ndev < 1 || !devs || nstream < 1 || seq_buffer_len < 0) {
                fprintf(stderr,
                        "%s:%d: error, wrong parameters value(s), need ndev>=1 and nstream>=1!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        // find number of numa nodes
        int found_nodes[MAX_NUMA_NODES];
        memset(found_nodes, 0, sizeof(found_nodes));

        int max_node = -1;

        // mapping between devs[ndev] <--> (numa_node, index_in_node)
        int *dev_node = (int *)Malloc(sizeof(*dev_node)*ndev);
        int *dev_lidx = (int *)Malloc(sizeof(*dev_lidx)*ndev);
        memset(dev_node, 0, sizeof(*dev_node)*ndev);
        memset(dev_lidx, 0, sizeof(*dev_lidx)*ndev);

        for(int i = 0; i < ndev; i++) {

                const int node = get_gpu_numa_node(devs[i]);
                
                if (node >= 0 && node < MAX_NUMA_NODES) {

                        dev_node[i] = node;
                        dev_lidx[i] = found_nodes[node];
                        
                        found_nodes[node]++;
                        if (node > max_node) {
                                max_node = node;
                        }
                } else {
                        fprintf(stderr,
                                "%s:%d error: GPU %d returned an out-of-bounds "
                                "NUMA node (%d)\n", __FILE__, __LINE__, devs[i], node);
                        exit(EXIT_FAILURE);
                }
        }
        int nnodes = max_node + 1;

        //printf("%s:%d: found %d numa nodes\n", __FILE__, __LINE__, nnodes);

        slotPool_t *pool = (slotPool_t *)Malloc(sizeof(*pool));

        pool->numa_nodes = nnodes;
        pool->total_slots = ndev*nstream;
        pool->fifo = (slotFifo_t *)Malloc(sizeof(*pool->fifo)*nnodes);

        pool->node_mem_ptr = (const unsigned char **)Malloc(sizeof(*pool->node_mem_ptr)*nnodes);
        memset(pool->node_mem_ptr, 0, sizeof(*pool->node_mem_ptr)*nnodes);

        // now for each numa node, create:
        // * 1 slot fifo;
        // * nstream slot info;

        for(int node = 0; node < nnodes; node++) {

                slotFifo_t *f = pool->fifo + node;

                // initialize fifo data
                memset(f, 0, sizeof(*f));
                omp_init_lock(&f->lock);

                // allocate gpus_x_node * nstream slotInfo_t
                int node_gpus = found_nodes[node];

                // there may be more numa nodes
                // in between nodes connected to GPUs
                // so node_gpus could be zero
                if (node_gpus == 0) {
                       continue; 
                }

                set_numa_bind(node);

                // set fifo data
                int nslot = node_gpus*nstream;

                f->info = (slotInfo_t *)Malloc(sizeof(*f->info)*nslot);

                f->size = nslot;
                f->count = nslot;
                f->first = 0;

                f->vals = (int *)Malloc(sizeof(*f->vals)*nslot);
                for(int i = 0; i < nslot; i++) {
                        f->vals[i] = i;
                }
                
                reset_numa_policy();
        }

        // now initialize slotInfo_t structs; for each GPU
        // set nstream structs; start from GPUs instead of 
        // numa nodes becasue we don't have nodes->gpu_list
        // mapping

        for(int i = 0; i < ndev; i++) {

                int dev = devs[i];
                int node = dev_node[i];
                int lidx = dev_lidx[i];

                // pointer to the slotInfo_t struct 
                // corresponding to the first stream for GPU dev
                slotInfo_t *sinfo = &pool->fifo[node].info[lidx*nstream];

                for(int j = 0; j < nstream; j++) {
                        setSlotInfo(node, dev, seq_buffer_len,
                                    init_seq_len_alloc_size,
                                    init_dev_oprofile_size,
                                    sinfo + j);
                }

                // use the perfectly placed pinned memory as the OpenMP hint;
                // grab the buffer from the very first stream on this node.
                if (lidx == 0) {
                        pool->node_mem_ptr[node] = (const unsigned char *)sinfo->fwdXmxBuf_h; 
                }
        }

        free(dev_node);
        free(dev_lidx);

	return pool;
}

// This version receives the numa node from which the slot must be secured. So
// even if OMP assign a task to a thread with a different affinty than the one
// specified, that thread is always guaranteed to find a free slot in the
// specified node (since proc_buffer() always sumbit exactly as many tasks as
// there are slots, ndev*nstream).
slotInfo_t *slotGet(int node, slotPool_t *pool) {

        slotFifo_t *f = pool->fifo + node;

        omp_set_lock(&f->lock);
        if (f->count == 0) {
                fprintf(stderr, "%s:%d: error slot fifo count is zero!\n",
                        __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        int slot = f->vals[f->first];
        f->first = (f->first == f->size-1) ? 0 : f->first+1;
        f->count--;
        omp_unset_lock(&f->lock);
        
        //printf("[%d], %s: node: %d, slot count: after get(): %d\n", omp_get_thread_num(), __func__, try_node, f->count);

        return f->info + slot;
}

void slotPut(slotInfo_t *info, slotPool_t *pool) {

        int node = info->numa_node;

        slotFifo_t *f = pool->fifo + node;

        int slot = info - f->info;
        if (slot < 0 || slot >= f->size) {
		fprintf(stderr, "%s:%d: error, computed slot not found (%d, max: %d)!\n",
			__FILE__, __LINE__, slot, f->size);
		exit(EXIT_FAILURE);
        }

	omp_set_lock(&f->lock);

	if (f->count >= f->size) {
		fprintf(stderr, "%s:%d: error slot fifo count is equal to slot fifo size!\n",
			__FILE__, __LINE__);
		exit(EXIT_FAILURE);
	}

	int i = (f->first + f->count) % f->size;
	f->vals[i] = slot;
	f->count++;
	
	//printf("[%d], %s: slot count: after put(): %d\n", omp_get_thread_num(), __func__, f->count);

	omp_unset_lock(&f->lock);

	return;
}

void slotPoolDestroy(slotPool_t *pool) {

        if (!pool) { return; }

        for(int node = 0; node < pool->numa_nodes; node++) {
                
                slotFifo_t *f = pool->fifo + node;

                omp_destroy_lock(&f->lock);
                free(f->vals);

                for(int i = 0; i < f->size; i++) {
                        destroySlotInfo(&f->info[i]);
                }
                free(f->info);
        }
        free(pool->fifo);
        free(pool->node_mem_ptr);
	free(pool);

	return;
}
