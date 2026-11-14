/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>
#include <time.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <stdarg.h> /* Added for variadic error functions */

void err_quit(const char *fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        vfprintf(stderr, fmt, ap);
        va_end(ap);
        exit(EXIT_FAILURE);
}

void err_sys(const char *fmt, ...) {
        va_list ap;
        va_start(ap, fmt);
        vfprintf(stderr, fmt, ap);
        fprintf(stderr, ": %s\n", strerror(errno));
        va_end(ap);
        exit(EXIT_FAILURE);
}

void *Malloc(size_t sz) {

	void *ptr;

	if (!sz) {
                err_quit("Allocating zero bytes...\n");
	}
	ptr = (void *)malloc(sz);
	if (!ptr) {
                err_quit("Cannot allocate %zu bytes...\n", sz);
	}
        //memset(ptr, 0x00, sz);
	return ptr;
}

void Free(void **ptr) {

	if (*ptr) {
		free(*ptr);
		*ptr = NULL;
	}
	return;
}

void *Realloc(void *ptr, size_t sz) {

        void *lp;

	if (!sz) {
		printf("%s: re-allocating to zero bytes, are you sure you want this?\n", __func__);
	}
        lp = (void *)realloc(ptr, sz);
        if (!lp && sz) {
                err_quit("Cannot reallocate to %zu bytes...\n", sz);
        }
        return lp;
}

FILE *Fopen(const char *path, const char *mode) {

        FILE *fp = NULL;
        fp = fopen(path, mode);
        if (!fp) {
                err_sys("Cannot open file %s", path);
        }
        return fp;
}

size_t Fwrite(const void *ptr, size_t size, size_t nmemb, FILE *stream) {

	size_t wmemb=0;

	wmemb = fwrite(ptr, size, nmemb, stream);
	if (wmemb < nmemb) {
                err_sys("Error while writing to file");
	}
	return wmemb;
}

size_t Fread(void *ptr, size_t size, size_t nmemb, FILE *stream) {

	size_t rmemb=0;

	rmemb = fread(ptr, size, nmemb, stream);
	if (rmemb < nmemb && ferror(stream)) {
                err_quit("Error while reading from file, could not read more than %zu elements!\n", rmemb);
	}
	return rmemb;
}

int Remove(const char *pathname) {

	int rv = remove(pathname);
	if (rv && errno != ENOENT) {
                err_sys("Error removing file %s", pathname); 
	}
	return rv;
}

off_t getFsize(const char *fpath) {

        struct stat     st;
        int             rv;

        rv = stat(fpath, &st);
        if (rv) {
                err_sys("Cannot stat file %s", fpath);
        }
        return st.st_size;
}

double Wtime(void) {
	struct timespec tp;

	int rv = clock_gettime(CLOCK_MONOTONIC, &tp);
	if(rv) return 0;

	return tp.tv_nsec/1.0E+9 + (double)tp.tv_sec;
}

FILE *Open_memstream(char **ptr, size_t *sizeloc) {

        FILE *fp = NULL;
        fp = open_memstream(ptr, sizeloc);
        if (!fp) {
                err_sys("Cannot memstream\n");
        }
        return fp;
}

void *Mmap(void *addr, size_t length, int prot, int flags, int fd, off_t offset) {

    void *ptr;

    ptr = mmap(addr, length, prot, flags, fd, offset);

    if (ptr == MAP_FAILED) {
        err_sys("Mmap error");
    }
    return ptr;
}

void Munmap(void *addr, size_t length) {
        if (munmap(addr, length) == -1) {
                err_sys("Munmap error");
        }
}

void *Map_file_ro(const char *filepath, size_t *out_size) {

        int fd;
        off_t size;
        void *ptr;

        if ((fd = open(filepath, O_RDONLY)) < 0) {
                err_sys("Map_file_ro: Cannot open %s", filepath);
        }

        size = getFsize(filepath);
        if (size == 0) {
                err_quit("Map_file_ro: File %s is empty\n", filepath);
        }

        ptr = Mmap(NULL, (size_t)size, PROT_READ, MAP_PRIVATE, fd, 0);

        if (close(fd) < 0) {
                err_sys("Map_file_ro: error closing fd for %s", filepath);
        }

        if (out_size) {
                *out_size = (size_t)size;
        }

        return ptr;
}

void Unmap_file(void *addr, size_t length) {

        Munmap(addr, length);
        return;
}
