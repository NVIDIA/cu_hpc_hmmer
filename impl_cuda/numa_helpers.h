/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __NUMA_HELPERS__
#define __NUMA_HELPERS__

/* Thin wrappers over the Linux NUMA syscalls (set_mempolicy/get_mempolicy/getcpu)
 * used to place the slot pool's host buffers on the node local to each GPU.
 * Deliberately syscall-based: no libnuma dependency.
 */

/* Upper bound on the NUMA node index accepted by set_numa_bind() and used to
 * size the node mask passed to set_mempolicy(); also the bound slotPoolCreate()
 * checks GPU node ids against. */
#define MAX_NUMA_NODES 256

#ifdef __cplusplus
extern "C" {
#endif

/* set_numa_bind()
 * Bind the CALLING THREAD's memory policy to <node> (MPOL_BIND), so that pages
 * faulted in from now on are taken from that node. Stays in effect until
 * reset_numa_policy(); no other thread is affected.
 *
 * Placement happens on first touch, so the policy has to be active when the
 * memory is populated, not merely when it is requested. Page-locked CUDA
 * allocations (cudaMallocHost) are backed at allocation time, which is why
 * setSlotInfo() only has to wrap the allocation calls themselves.
 *
 * Exits if <node> is outside [0, MAX_NUMA_NODES) or if set_mempolicy() fails.
 */
void set_numa_bind(int node);

/* reset_numa_policy()
 * Restore the calling thread's default memory policy (MPOL_DEFAULT), undoing a
 * previous set_numa_bind(). Call it as soon as the node-local allocations are
 * done, so the thread is not left bound for the rest of the run.
 */
void reset_numa_policy();

/* get_current_numa_node()
 * Return the NUMA node the calling thread is running on right now (via getcpu()),
 * or 0 if the syscall fails. The answer is a snapshot: an unpinned thread may
 * migrate immediately afterwards.
 */
int get_current_numa_node();

/* get_gpu_numa_node()
 * Return the NUMA node CUDA device <cuda_device> is attached to, read from
 * /sys/bus/pci/devices/<domain:bus:device>.0/numa_node (PCI function .0 is
 * assumed, which is standard for GPUs).
 *
 * Never returns a negative value: if the sysfs entry is missing or unreadable,
 * or reports -1 because the platform exposes no NUMA affinity for the device,
 * node 0 is returned so callers never attempt to bind to node -1. A caller that
 * needs to distinguish "really node 0" from "unknown" cannot do so through this
 * interface.
 */
int get_gpu_numa_node(int cuda_device);

/* verify_allocation_locality()
 * Debug helper: check whether <ptr> is physically mapped on <expected_node>,
 * using get_mempolicy(MPOL_F_NODE|MPOL_F_ADDR). Returns 1 on a match, 0
 * otherwise, reporting the mismatch to stderr and naming the buffer
 * <buffer_name>.
 *
 * Only meaningful after the page has been touched: an allocated but never-written
 * page has no physical page behind it yet and is reported as unmapped.
 */
int verify_allocation_locality(void *ptr, int expected_node, const char *buffer_name);

#ifdef __cplusplus
}
#endif

#endif
