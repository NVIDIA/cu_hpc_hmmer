/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __CU_SLOT_H__
#define __CU_SLOT_H__

/* NUMA-aware pool of GPU work slots.
 *
 * A "slot" is one unit of concurrent GPU work: a CUDA stream on one device plus
 * all the device- and host-side buffers a single filter-pipeline pass needs. The
 * pool holds ndev*nstream of them, grouped by the NUMA node each GPU hangs off,
 * so a worker can take a slot whose memory is local to the socket it runs on.
 *
 * Usage from the drivers: build once with slotPoolCreate(), then per work unit
 * slotGet(node) -> run the filters -> slotPut(); slotPoolDestroy() at the end.
 *
 * This header does not include its own dependencies: include "omp.h",
 * "oprofile.h" and "cuFilter.h" (for omp_lock_t, oprofile_t and cuFilterCtx_t)
 * before it.
 */

/* slotInfo_t
 * One GPU work slot. Holds the CUDA stream all of the slot's kernels run on, the
 * device-side filter state <ctx>, the device copy of the current optimized
 * profile <cuOP_d>, and the pinned host buffers the driver stages the filter
 * results back into. Every allocation below is made while bound to <numa_node>,
 * the node the GPU is attached to.
 */
typedef struct {

        int dev;            // CUDA device index (after CUDA_VISIBLE_DEVICES)
        int numa_node;      // NUMA node of this GPU; all buffers below are bound to it

        cudaStream_t stream;    // every kernel/copy for this slot is issued here
        cuFilterCtx_t *ctx;     // device-side filter state (pass counters, indices, XMX buffers)

        oprofile_t *cuOP_d;     // device copy of the current profile; grown in place by optProfileHostToDev()

        long long *xmxOff_h;    // pinned [seq_buffer_len+1]: offsets into the two XMX buffers below
        float     *fwdXmxBuf_h; // xmx buffers computed by forward
        float     *bckXmxBuf_h; // xmx buffers computed by backward
        size_t    xmxBuf_alloc; // current byte size of EACH of fwd/bckXmxBuf_h; the driver
                                // grows both when a batch of survivors doesn't fit

        // some backward xmx buffers use own scale
        unsigned char *bckHasOwnScale_h; // pinned [seq_buffer_len]

        long long *fwdPassInd_h; // pinned [seq_buffer_len]: indices, into the driver's sequence
                                 // buffer, of the sequences that passed Forward
        float     *fwdPassScr_h; // pinned [seq_buffer_len]: their Forward scores

} slotInfo_t;

/* slotFifo_t
 * Lock-protected circular free list of the slots belonging to one NUMA node.
 * <vals> holds indices into <info>; the <count> free ones start at <first>.
 * <size> is (GPUs on this node)*nstream. A node with no GPU still gets an entry,
 * zeroed: <size> 0 and <info> NULL.
 */
typedef struct {

        int size;       // ngpu*nstream
        int count;      // slots currently free
        int first;      // index in vals[] of the next slot handed out
        int *vals;      // [size] circular buffer of free slot indices

        omp_lock_t lock; // guards count/first/vals

        slotInfo_t *info; //[ngpu*nstream]

} slotFifo_t;

/* slotPool_t
 * The whole pool. <fifo> is indexed by NUMA node number, with <numa_nodes> equal
 * to (highest GPU-owning node index)+1 -- so nodes that host no GPU are present
 * but empty, and the index is always the real node number. <total_slots> is
 * ndev*nstream, the pool-wide slot count the drivers use to size their task
 * fan-out.
 */
typedef struct {

        int numa_nodes;
        int total_slots;

        // this will point to numa_nodes allocations
        // on the available numa nodes; it will only
        // be used to set the task affinity when
        // submitting GPU tasks
        const unsigned char **node_mem_ptr; // [numa_nodes]

        slotFifo_t *fifo; // [numa_nodes]

} slotPool_t;

#ifdef __cplusplus
extern "C" {
#endif

/* slotPoolCreate()
 * Build the slot pool for the <ndev> devices listed in <devs>, with <nstream>
 * slots per device.
 *
 * Each device is mapped to its NUMA node (get_gpu_numa_node()) and its slots are
 * created while bound to that node, so the pinned host buffers are physically
 * local to the GPU. Per slot this creates a CUDA stream, a filter context, a
 * device profile buffer of <init_dev_oprofile_size> bytes, and the pinned
 * staging buffers sized from <seq_buffer_len> -- the XMX buffers are presized for
 * 5% of <seq_buffer_len> sequences of <init_seq_len_alloc_size> residues each and
 * are grown on demand later by the driver.
 *
 * Returns the pool (release with slotPoolDestroy()). Exits on invalid arguments
 * (needs ndev>=1, nstream>=1, devs non-NULL) or a failed allocation.
 */
slotPool_t *slotPoolCreate(int ndev, int *devs, int nstream,
                           int seq_buffer_len,
                           int init_seq_len_alloc_size,
                           int init_dev_oprofile_size);

/* slotGet()
 * Take a free slot from <node>'s FIFO. The caller owns it until it hands it back
 * with slotPut().
 *
 * The node is an argument rather than being derived from the running thread so
 * that a task which OpenMP happens to schedule on a thread with different
 * affinity still draws from the node the work was submitted for.
 *
 * This does NOT block: if the node's FIFO is empty it prints an error and exits.
 * Callers must therefore never have more than pool->fifo[node].size slotGet()
 * calls outstanding on a node -- proc_buffers() guarantees this by submitting
 * exactly that many tasks per node.
 */
slotInfo_t *slotGet(int node, slotPool_t *pool);

/* slotPut()
 * Return <info>, obtained from slotGet() on this <pool>, to the FIFO of the node
 * it came from (taken from info->numa_node). Exits if <info> does not point into
 * that node's slot array or if the FIFO is already full.
 */
void slotPut(slotInfo_t *info, slotPool_t *pool);

/* slotPoolDestroy()
 * Tear down every slot (CUDA stream, filter context, device profile and pinned
 * host buffers), destroy the per-node locks, and free the pool itself. No-op on
 * a NULL <pool>.
 */
void slotPoolDestroy(slotPool_t *pool);

/* verify_allocation_locality()   [defined in numa_helpers.c; see numa_helpers.h]
 * Debug helper: check that <ptr> is physically mapped on <expected_node>.
 * Returns 1 on a match, 0 otherwise (reporting to stderr, naming the buffer
 * <buffer_name>). Only meaningful once the page has been touched: an allocated
 * but never-written page has no physical page yet and reports as unmapped.
 */
int verify_allocation_locality(void *ptr, int expected_node, const char *buffer_name);

#ifdef __cplusplus
}
#endif

#endif
