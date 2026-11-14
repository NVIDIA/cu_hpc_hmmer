/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cuda_runtime.h>

#include "numa_helpers.h"
#include "cudamacro.h"
#include "utils.h"

#define BITS_PER_ULONG (sizeof(unsigned long)*8)

#define MPOL_DEFAULT 0                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           
#define MPOL_BIND    2

// Flags from linux/mempolicy.h
#define MPOL_F_NODE (1<<0)
#define MPOL_F_ADDR (1<<1)

#define DIV_UP(a,b) (((a)+((b)-1))/(b))

/**
 * Queries the Linux kernel for the physical NUMA node of a given memory address.
 * * @param ptr The memory address to check.
 * @return The NUMA node ID (>= 0) on success, or -1 if the query fails.
 */
static int get_numa_node_of_address(void *ptr) {
        int node = -1;

        // When using MPOL_F_NODE | MPOL_F_ADDR, the kernel writes the physical 
        // NUMA node ID into the first argument (which is normally used for 'mode').
        // The nodemask and maxnode arguments are ignored, so we pass NULL and 0.
        if (syscall(__NR_get_mempolicy, &node, NULL, 0, ptr, MPOL_F_NODE | MPOL_F_ADDR) != 0) {
                // This usually happens if the pointer is invalid, or if the memory 
                // has been malloc'd but not yet "first-touched" (so no physical page exists).
                perror("get_mempolicy failed");
                return -1;
        }

        return node;
}

/**
 * Convenience function to verify and print the locality of a buffer.
 */
int verify_allocation_locality(void *ptr, int expected_node, const char *buffer_name) {
        int actual_node = get_numa_node_of_address(ptr);

        if (actual_node == expected_node) {
                // printf("[PASS] %s is physically mapped on target Node %d\n", buffer_name, actual_node);
                return 1;
        } else if (actual_node == -1) {
                fprintf(stderr, "[FAIL] %s memory is unmapped or invalid pointer.\n", buffer_name);
                return 0;
        } else {
                fprintf(stderr, "[FAIL] %s is on Node %d, but expected Node %d!\n", 
                                buffer_name, actual_node, expected_node);
                return 0;
        }
}

void set_numa_bind(int node) {

        if (node < 0 || node >= MAX_NUMA_NODES) {
                fprintf(stderr, "%s:%d: node %d exceeds MAX_NUMA_NODES\n", __func__, __LINE__, node);
                exit(EXIT_FAILURE);
        }

        unsigned long nodemask[DIV_UP(MAX_NUMA_NODES, BITS_PER_ULONG)] = {0};

        nodemask[node / BITS_PER_ULONG] = 1UL << (node % BITS_PER_ULONG);

        if (syscall(__NR_set_mempolicy, MPOL_BIND, nodemask, MAX_NUMA_NODES) != 0) {
                fprintf(stderr, "%s:%d: set_mempolicy failed", __func__, __LINE__);
                exit(EXIT_FAILURE);
        }
        return;
}

void reset_numa_policy() {                                                                                                                                                                                                                                                                                                                                                                                                                                                                                
        syscall(__NR_set_mempolicy, MPOL_DEFAULT, NULL, 0);
}

int get_current_numa_node() {

        unsigned int cpu, node;

        // linux getcpu system call
        if (syscall(SYS_getcpu, &cpu, &node, NULL) == 0) {
                return (int)node;
        }

        // fallback 
        return 0; 
}

int get_gpu_numa_node(int cuda_device) {

        int pci_bus;
        int pci_dev;
        int pci_domain;
        
        CHECK_CUDA(cudaDeviceGetAttribute(&pci_bus,    cudaDevAttrPciBusId,      cuda_device));
        CHECK_CUDA(cudaDeviceGetAttribute(&pci_dev,    cudaDevAttrPciDeviceId,   cuda_device));
        CHECK_CUDA(cudaDeviceGetAttribute(&pci_domain, cudaDevAttrPciDomainId,   cuda_device));

        char path[256];
        // .0 is hardcoded for the PCI function, which is standard for GPUs
        snprintf(path,
                 sizeof(path),
                 "/sys/bus/pci/devices/%04x:%02x:%02x.0/numa_node",
                 pci_domain, pci_bus, pci_dev);

        int numa_node = -1;

        FILE *f = fopen(path, "r");
        if (!f || (fscanf(f, "%d", &numa_node) != 1)) {
                numa_node = 0; // Fallback if file is absent or empty/unreadable
        }
        if (f) fclose(f);

        // sysfs returns -1 if NUMA mapping is unsupported by the BIOS/OS.
        // We force it to 0 so the application doesn't try to bind to node -1.
        return (numa_node >= 0) ? numa_node : 0; 
}

