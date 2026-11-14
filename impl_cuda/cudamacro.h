/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 */
#ifndef __CUDA_MACRO_H__
#define __CUDA_MACRO_H__

#define CHECK_CUDA(call) {                                                   \
    cudaError_t err = call;                                                    \
    if( cudaSuccess != err) {                                                \
        fprintf(stderr, "Cuda error in file '%s' in line %i : %s.\n",        \
                __FILE__, __LINE__, cudaGetErrorString( err) );              \
        exit(EXIT_FAILURE);                                                  \
    }}

#define CHECK_ERROR(errorMessage) {                                          \
    cudaError_t err = cudaGetLastError();                                    \
    if( cudaSuccess != err) {                                                \
        fprintf(stderr, "Cuda error: %s in file '%s' in line %i : %s.\n",    \
                errorMessage, __FILE__, __LINE__, cudaGetErrorString( err) );\
        exit(EXIT_FAILURE);                                                  \
    }}

#ifdef USE_NVTX
#include "nvtx3/nvToolsExt.h"

#define NVTX_GREEN  (0)
#define NVTX_BLUE   (1)
#define NVTX_YELLOW (2)
#define NVTX_PURPLE (3)
#define NVTX_CYAN   (4)
#define NVTX_RED    (5)
#define NVTX_WHITE  (6)
#define NVTX_GREY   (7)

/* Shared 8-color palette. Function-local static => internal linkage, so this
 * header can be included by several translation units of one binary without
 * multiple-definition link errors. */
static inline uint32_t nvtx_palette(uint32_t i) {
        static const uint32_t colors[] = {
                /*NVTX_GREEN */ 0xff00ff00, /*NVTX_BLUE  */ 0xff0000ff,
                /*NVTX_YELLOW*/ 0xffffff00, /*NVTX_PURPLE*/ 0xffff00ff,
                /*NVTX_CYAN  */ 0xff00ffff, /*NVTX_RED   */ 0xffff0000, 
                /*NVTX_WHITE */ 0xffffffff, /*NVTX_GREY  */ 0xffa0a0a0
        };
        return colors[i % (sizeof(colors)/sizeof(colors[0]))];
}

/* Stable palette color from a lightweight djb2 hash of the range name. */
static inline uint32_t nvtx_name_color(const char *s) {
        uint32_t h = 5381;
        for (; *s; ++s) { h = ((h << 5) + h) + (unsigned char)*s; }  /* h*33 + c */
        return nvtx_palette(h);
}

#define PUSH_RANGE_IMPL(name, argb) do { \
        nvtxEventAttributes_t eventAttrib = {0}; \
        eventAttrib.version       = NVTX_VERSION; \
        eventAttrib.size          = NVTX_EVENT_ATTRIB_STRUCT_SIZE; \
        eventAttrib.colorType     = NVTX_COLOR_ARGB; \
        eventAttrib.color         = (argb); \
        eventAttrib.messageType   = NVTX_MESSAGE_TYPE_ASCII; \
        eventAttrib.message.ascii = (name); \
        nvtxRangePushEx(&eventAttrib); \
} while (0)

/* PUSH_RANGE(name)      -> color hashed from <name>
 * PUSH_RANGE(name, cid) -> color = palette entry <cid> (explicit, as before) */
#define PUSH_RANGE1(name)      PUSH_RANGE_IMPL(name, nvtx_name_color(name))
#define PUSH_RANGE2(name, cid) PUSH_RANGE_IMPL(name, nvtx_palette(cid))
#define PUSH_RANGE_PICK(_1, _2, NAME, ...) NAME
#define PUSH_RANGE(...) PUSH_RANGE_PICK(__VA_ARGS__, PUSH_RANGE2, PUSH_RANGE1)(__VA_ARGS__)

#define POP_RANGE nvtxRangePop();

#else

#define PUSH_RANGE(name,cid)
#define POP_RANGE

#endif

#endif
