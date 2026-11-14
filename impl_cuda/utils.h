/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __UTILS_H__
#define __UTILS_H__

#ifdef __cplusplus
#define UTILS_LINKAGE "C"
#else
#define UTILS_LINKAGE
#endif

extern UTILS_LINKAGE void *Malloc(size_t sz);
extern UTILS_LINKAGE void Free(void **ptr);
extern UTILS_LINKAGE void *Realloc(void *ptr, size_t sz);
extern UTILS_LINKAGE FILE *Fopen(const char *path, const char *mode);
extern UTILS_LINKAGE size_t Fwrite(const void *ptr, size_t size, size_t nmemb, FILE *stream);
extern UTILS_LINKAGE size_t Fread(void *ptr, size_t size, size_t nmemb, FILE *stream);
extern UTILS_LINKAGE int Remove(const char *pathname);
extern UTILS_LINKAGE off_t getFsize(const char *fpath);
extern UTILS_LINKAGE double Wtime(void);
extern UTILS_LINKAGE FILE *Open_memstream(char **ptr, size_t *sizeloc);
extern UTILS_LINKAGE void *Mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset);
extern UTILS_LINKAGE void Munmap(void *addr, size_t length);
extern UTILS_LINKAGE void *Map_file_ro(const char *filepath, size_t *out_size);
extern UTILS_LINKAGE void Unmap_file(void *addr, size_t length);

#endif
