/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include "cudamacro.h"
#include "global.h"
//#include "utils.h"

#include "oprofile.h"
#include "cuFilter.h"
#include "cuVit.h"

#include "cuda_helpers.cuh"

// for std::sort, used to debug
//#include <algorithm>

#define NTHREAD (64)

#define MIN_NTH   (1)
#define MAX_NTH (512)

#define MIN_NIT  (2)
#define MAX_NIT (16)

//#define USE_S16X2_VERSION

typedef struct {
        float scale;
        short base;
        short ddbound;
} vit_param_t;

__device__ __forceinline__ short wordify_d(float scale, float val) { 

        val = roundf(scale * val);  
        if      (val >=  32767.0f) return  32767;
        else if (val <= -32768.0f) return -32768;
        return (short)val;
}

#if 0
template<int BDIM_X>
__device__ void print_vect(const char *s, unsigned int v) {
        
        const int tidx = threadIdx.x;
        const int tidy = threadIdx.y;
        const unsigned int gmsk = ((1ull << BDIM_X)-1) << ((tidy%(WARP_SIZE/BDIM_X))*BDIM_X);

        if (!tidx) {
                printf("%s:", s);
        }
        __syncwarp(gmsk);

        for(int i = 0; i < BDIM_X; i++) {
                if (tidx == i) {
                        for(int m = 0; m < 2; m++) {
                                printf(" %6d", short(0xFFFF & (v >> (m*16))));
                        }
                }
                __syncwarp(gmsk);
        }
        
        if (!tidx) {
                printf("\n");
        }
        __syncwarp(gmsk);
}
#endif

// this needs to be called in a fully unrolled loop so that the compiler can
// figure out which element is accessed at compile time
template<int N>
__device__ __forceinline__ short getElem(const int i, const short2 (&v)[N]) {

        short ret;
        ret = (i % 2) ? v[i/2].y : v[i/2].x;
        return ret;
}

#ifndef USE_S16X2_VERSION
template<int BDIM_X, // pow2 in [1,2,..., MAX_NTH]
         int BDIM_Y, // if BDIM_X <= 32: NTHREAD/BDIM_X; else: 1
         int Q>
__global__
__launch_bounds__(BDIM_X*BDIM_Y)
void Vit_k(const __grid_constant__ vit_param_t param,
           const long long nseq,
           const long long *__restrict__ seqIds,
           const long long *__restrict__ seqOffs,
           const unsigned char *__restrict__ seqData,
           const short *__restrict__ rwv,
           const short *__restrict__ twv_BM,
           const short *__restrict__ twv_MM,
           const short *__restrict__ twv_IM,
           const short *__restrict__ twv_DM,
           const short *__restrict__ twv_MD,
           const short *__restrict__ twv_MI,
           const short *__restrict__ twv_II,
           const short *__restrict__ twv_DD,
           const double F2,
           const double *__restrict__ P,
                 float *__restrict__ score) {

        constexpr int M32K = -32768;

        const int tidx = threadIdx.x;
        const int tidy = threadIdx.y;

        const long long gid = (long long)blockIdx.x*BDIM_Y + tidy;
        if (gid >= nseq) {
                return;
        }
        const long long seqId = seqIds[gid];

        if (!(P[gid] > F2)) {
                // viterbi score needs not be computed,
                // Vit_finalize_k() will reread P and will
                // let pass the seqData that verify this cond
                return;
        }

        const int seqLen = seqOffs[seqId+1]-seqOffs[seqId];
        const unsigned char *__restrict__ seqPtr = seqData + seqOffs[seqId];
#if 0
        if (!tidx && seqId == 19) {
                printf("%s:%d: seqLen: %d [%d %d %d, ... %d %d %d]\n", __func__, __LINE__,
                        seqLen, seqPtr[0], seqPtr[1], seqPtr[2], seqPtr[seqLen-3], seqPtr[seqLen-2], seqPtr[seqLen-1]);
        }
#endif
        int locXw[P7O_NXSTATES][P7O_NXTRANS];
        const float pmove = (2.0f + 1.0f)/(float(seqLen) + 2.0f + 1.0f);

        const int word0 = wordify_d(param.scale, -CONST_LOG2);
        const int word1 = wordify_d(param.scale, logf(pmove)); // original cose uses log()

        locXw[P7O_E][P7O_LOOP] = word0;
        locXw[P7O_E][P7O_MOVE] = word0;

        locXw[P7O_N][P7O_LOOP] = 0;
        locXw[P7O_N][P7O_MOVE] = word1;

        locXw[P7O_J][P7O_LOOP] = 0;
        locXw[P7O_J][P7O_MOVE] = word1;

        locXw[P7O_C][P7O_LOOP] = 0;
        locXw[P7O_C][P7O_MOVE] = word1;

        twv_BM += tidx;
        twv_MM += tidx;
        twv_IM += tidx;
        twv_DM += tidx;
        twv_MD += tidx;
        twv_MI += tidx;
        twv_II += tidx;
        twv_DD += tidx;

        constexpr int N_LOC = DIV_UP(Q, 2);

        short2 loc_BM[N_LOC];
        short2 loc_MM[N_LOC];
        short2 loc_IM[N_LOC];
        short2 loc_DM[N_LOC];
        short2 loc_MD[N_LOC];
        short2 loc_MI[N_LOC];
        short2 loc_II[N_LOC];
        short2 loc_DD[N_LOC];

        #pragma unroll
        for(int j = 0; j < Q/2; j++) {
                loc_BM[j].x = twv_BM[(2*j+0)*BDIM_X];
                loc_MM[j].x = twv_MM[(2*j+0)*BDIM_X];
                loc_IM[j].x = twv_IM[(2*j+0)*BDIM_X];
                loc_DM[j].x = twv_DM[(2*j+0)*BDIM_X];
                loc_MD[j].x = twv_MD[(2*j+0)*BDIM_X];
                loc_MI[j].x = twv_MI[(2*j+0)*BDIM_X];
                loc_II[j].x = twv_II[(2*j+0)*BDIM_X];
                loc_DD[j].x = twv_DD[(2*j+0)*BDIM_X];
                
                loc_BM[j].y = twv_BM[(2*j+1)*BDIM_X];
                loc_MM[j].y = twv_MM[(2*j+1)*BDIM_X];
                loc_IM[j].y = twv_IM[(2*j+1)*BDIM_X];
                loc_DM[j].y = twv_DM[(2*j+1)*BDIM_X];
                loc_MD[j].y = twv_MD[(2*j+1)*BDIM_X];
                loc_MI[j].y = twv_MI[(2*j+1)*BDIM_X];
                loc_II[j].y = twv_II[(2*j+1)*BDIM_X];
                loc_DD[j].y = twv_DD[(2*j+1)*BDIM_X];
        }
        if constexpr(Q % 2) {
                loc_BM[N_LOC-1].x = twv_BM[(Q-1)*BDIM_X];
                loc_MM[N_LOC-1].x = twv_MM[(Q-1)*BDIM_X];
                loc_IM[N_LOC-1].x = twv_IM[(Q-1)*BDIM_X];
                loc_DM[N_LOC-1].x = twv_DM[(Q-1)*BDIM_X];
                loc_MD[N_LOC-1].x = twv_MD[(Q-1)*BDIM_X];
                loc_MI[N_LOC-1].x = twv_MI[(Q-1)*BDIM_X];
                loc_II[N_LOC-1].x = twv_II[(Q-1)*BDIM_X];
                loc_DD[N_LOC-1].x = twv_DD[(Q-1)*BDIM_X];
                
                loc_BM[N_LOC-1].y = M32K;
                loc_MM[N_LOC-1].y = M32K;
                loc_IM[N_LOC-1].y = M32K;
                loc_DM[N_LOC-1].y = M32K;
                loc_MD[N_LOC-1].y = M32K;
                loc_MI[N_LOC-1].y = M32K;
                loc_II[N_LOC-1].y = M32K;
                loc_DD[N_LOC-1].y = M32K;
        }

        // same values for all threads
        int xN = param.base;
        int xB = xN + locXw[P7O_N][P7O_MOVE];
        int xJ = M32K;
        int xC = M32K;
        //short xE = M32K;

        rwv += tidx; 

        int M[Q];
        int D[Q]; 
        int I[Q]; 
        
        #pragma unroll
        for(int l = 0; l < Q; l++) {
                M[l] = M32K;
                D[l] = M32K; 
                I[l] = M32K; 
        }

        for(int i = 0; i < seqLen; i++) {

                const short *__restrict__ rwvRow = rwv + seqPtr[i]*Q*BDIM_X;

                int dcv   = M32K;
                int xEv   = M32K;
                int Dmaxv = M32K;
                int xBv   = xB;

                int __m = M[Q-1];
                int __d = D[Q-1];
                int __i = I[Q-1];

                __group_shfl_up<BDIM_X, M32K>(__m, __d, __i);

                // M, I, D contains the values for previous i
                #pragma unroll
                for(int j = 0; j < Q; j++) {

                        int sv;
                        sv  =         xBv + getElem<N_LOC>(j, loc_BM);
                        sv  = max(sv, __m + getElem<N_LOC>(j, loc_MM));
                        sv  = max(sv, __i + getElem<N_LOC>(j, loc_IM));
                        sv  = max(sv, __d + getElem<N_LOC>(j, loc_DM));
                        sv += rwvRow[j*BDIM_X];

                        xEv = max(xEv, sv);

                        __m = M[j];
                        __d = D[j];
                        __i = I[j];

                        M[j] = sv;
                        D[j] = dcv;

                        dcv = sv + getElem<N_LOC>(j, loc_MD);
                        Dmaxv = max(Dmaxv, dcv);

                        I[j] = max(__m + getElem<N_LOC>(j, loc_MI),
                                   __i + getElem<N_LOC>(j, loc_II));
                }

                //xE = esl_sse_hmax_epi16(xEv);
                xEv = __group_max<BDIM_X>(xEv);
                int xE = xEv;

                // check eslERANGE error and in case exit
                //if (xE >= 32767) { *ret_sc = eslINFINITY; return eslERANGE; } // immediately detect overflow
                if (xE >= 32767) {
                        if (!tidx) {
                                score[seqId] = INFINITY;
                        }
                        return;
                }

                xN += locXw[P7O_N][P7O_LOOP];

                xC = max(xC + locXw[P7O_C][P7O_LOOP],
                         xE + locXw[P7O_E][P7O_MOVE]);

                xJ = max(xJ + locXw[P7O_J][P7O_LOOP],
                         xE + locXw[P7O_E][P7O_LOOP]);

                xB = max(xJ + locXw[P7O_J][P7O_MOVE],
                         xN + locXw[P7O_N][P7O_MOVE]);

                //Dmax = esl_sse_hmax_epi16(Dmaxv);
                Dmaxv = __group_max<BDIM_X>(Dmaxv);
#if 0
                if (!__group_match_all(Dmaxv)) {
                        printf("block %u threads have different Dmax: %hd\n", blockIdx.x, Dmaxv);
                }
#endif
                int Dmax = Dmaxv;
                if (Dmax + param.ddbound > xB) {

                        __group_shfl_up<BDIM_X, M32K>(dcv);

                        #pragma unroll
                        for(int j = 0; j < Q; j++) {
                                int tmp = max(dcv, D[j]);

                                D[j] = tmp;
                                dcv = tmp + getElem<N_LOC>(j, loc_DD);
                        }
                        int j;
                        do {
                                __group_shfl_up<BDIM_X, M32K>(dcv);
                        
                                #pragma unroll
                                for(j = 0; j < Q; j++) {

                                        int tmp = D[j];
                                        if (!__group_any<BDIM_X>(dcv > tmp)) {
                                                break;
                                        }
                                        tmp = max(dcv, tmp);

                                        D[j] = tmp;
                                        dcv = tmp + getElem<N_LOC>(j, loc_DD);
                                }
                        } while (j == Q);
                } else {
                        __group_shfl_up<BDIM_X, M32K>(dcv);
                        D[0] = dcv;
                }
        }

        // tidx 0 has the updated xC value
        if (!tidx) {
                float sc = -INFINITY;
                if (xC > M32K) {
                        sc = float(xC) + float(locXw[P7O_C][P7O_MOVE]) - float(param.base);
                        sc = sc/param.scale - 3.0;
                }
                score[seqId] = sc;
        }
        return;
}

#else // s16x2 version

__device__ __forceinline__ unsigned int max_s16x2(unsigned int a, unsigned int b) {

        unsigned int result = 0;
#ifdef USE_2XALU_INSTRUCTIONS
        // fast path for hopper + blackwell variants (sm_90+)
        #pragma message("Using max.s16x2 ptx instruction for Viterbi kernel")
        asm ("max.s16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
#else
        // fallback for other architectures

        // best on sm_100
        result = __vmaxs2(a, b);
        //result = __viaddmax_s16x2(a, 0, b);
#endif
        return result;
}

__device__ __forceinline__ unsigned int add_sat_s16x2(unsigned int a, unsigned int b) {

        unsigned int result = 0;
#ifdef USE_2XALU_INSTRUCTIONS
        // fast path: blackwell variants (sm_120f+)
        #pragma message("Using add.sat.s16x2 ptx instruction for Viterbi kernel")
        asm("add.sat.s16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
#else
        // fallback for other architectures
        
        // best on sm_100
        result = __vaddss2(a, b);
        //asm("vadd2.s32.s32.s32.sat %0, %1, %2, %0;" : "+r"(result) : "r"(a), "r"(b));
#endif
        return result;
}

template<int BDIM_X, // pow2 in [1,2,..., 1024]
         int BDIM_Y, // if BDIM_X <= 32: NTHREAD/BDIM_X; else: 1
         int Q>
__global__
__launch_bounds__(BDIM_X*BDIM_Y)
void Vit_k(const __grid_constant__ vit_param_t param,
           const long long nseq,
           const long long *__restrict__ seqIds,
           const long long *__restrict__ seqOffs,
           const unsigned char *__restrict__ seqData,
           const short *__restrict__ rwv,
           const short *__restrict__ twv_BM,
           const short *__restrict__ twv_MM,
           const short *__restrict__ twv_IM,
           const short *__restrict__ twv_DM,
           const short *__restrict__ twv_MD,
           const short *__restrict__ twv_MI,
           const short *__restrict__ twv_II,
           const short *__restrict__ twv_DD,
           const double F2,
           const double *__restrict__ P,
                 float *__restrict__ score) {

        constexpr short M32K = -32768;
        constexpr unsigned int M32KV = 0x80008000;

        const int tidx = threadIdx.x;
        const int tidy = threadIdx.y;

        const long long gid = (long long)blockIdx.x*BDIM_Y + tidy;
        if (gid >= nseq) {
                return;
        }
        const long long seqId = seqIds[gid];

        if (!(P[gid] > F2)) {
                // viterbi score needs not be computed,
                // Vit_finalize_k() will reread P and will
                // let pass the seqData that verify this cond
                return;
        }

        const int seqLen = seqOffs[seqId+1]-seqOffs[seqId];
        const unsigned char *__restrict__ seqPtr = seqData + seqOffs[seqId];
#if 0
        if (!tidx && seqId == 19) {
                printf("%s:%d: seqLen: %d [%d %d %d, ... %d %d %d]\n", __func__, __LINE__,
                        seqLen, seqPtr[0], seqPtr[1], seqPtr[2], seqPtr[seqLen-3], seqPtr[seqLen-2], seqPtr[seqLen-1]);
        }
#endif
        int locXw[P7O_NXSTATES][P7O_NXTRANS];
        const float pmove = (2.0f + 1.0f)/(float(seqLen) + 2.0f + 1.0f);

        const int word0 = wordify_d(param.scale, -CONST_LOG2);
        const int word1 = wordify_d(param.scale, logf(pmove)); // original cose uses log()

        locXw[P7O_E][P7O_LOOP] = word0;
        locXw[P7O_E][P7O_MOVE] = word0;

        locXw[P7O_N][P7O_LOOP] = 0;
        locXw[P7O_N][P7O_MOVE] = word1;

        locXw[P7O_J][P7O_LOOP] = 0;
        locXw[P7O_J][P7O_MOVE] = word1;

        locXw[P7O_C][P7O_LOOP] = 0;
        locXw[P7O_C][P7O_MOVE] = word1;

        // same values for all threads
        short xN = param.base;
        short xB = xN + locXw[P7O_N][P7O_MOVE];
        short xJ = M32K;
        short xC = M32K;
        //short xE = M32K;

        const unsigned int *rwv_vec = reinterpret_cast<const unsigned int *>(rwv);

        const unsigned int *twv_vec_BM = reinterpret_cast<const unsigned int *>(twv_BM);
        const unsigned int *twv_vec_MM = reinterpret_cast<const unsigned int *>(twv_MM);
        const unsigned int *twv_vec_IM = reinterpret_cast<const unsigned int *>(twv_IM);
        const unsigned int *twv_vec_DM = reinterpret_cast<const unsigned int *>(twv_DM);
        const unsigned int *twv_vec_MD = reinterpret_cast<const unsigned int *>(twv_MD);
        const unsigned int *twv_vec_MI = reinterpret_cast<const unsigned int *>(twv_MI);
        const unsigned int *twv_vec_II = reinterpret_cast<const unsigned int *>(twv_II);
        const unsigned int *twv_vec_DD = reinterpret_cast<const unsigned int *>(twv_DD);

        rwv_vec += tidx; 
                
        twv_vec_BM += tidx;
        twv_vec_MM += tidx;
        twv_vec_IM += tidx;
        twv_vec_DM += tidx;
        twv_vec_MD += tidx;
        twv_vec_MI += tidx;
        twv_vec_II += tidx;
        twv_vec_DD += tidx;
 
        unsigned int loc_BM[Q];
        unsigned int loc_MM[Q];
        unsigned int loc_IM[Q];
        unsigned int loc_DM[Q];
        unsigned int loc_MD[Q];
        unsigned int loc_MI[Q];
        unsigned int loc_II[Q];
        unsigned int loc_DD[Q];

        #pragma unroll
        for(int j = 0; j < Q; j++) {
                loc_BM[j] = twv_vec_BM[j*BDIM_X];
                loc_MM[j] = twv_vec_MM[j*BDIM_X];
                loc_IM[j] = twv_vec_IM[j*BDIM_X];
                loc_DM[j] = twv_vec_DM[j*BDIM_X];
                loc_MD[j] = twv_vec_MD[j*BDIM_X];
                loc_MI[j] = twv_vec_MI[j*BDIM_X];
                loc_II[j] = twv_vec_II[j*BDIM_X];
                loc_DD[j] = twv_vec_DD[j*BDIM_X];
        }

        unsigned int M[Q];
        unsigned int D[Q]; 
        unsigned int I[Q]; 
        
        #pragma unroll
        for(int l = 0; l < Q; l++) {
                M[l] = M32KV;
                D[l] = M32KV; 
                I[l] = M32KV; 
        }

        for(int i = 0; i < seqLen; i++) {

                const unsigned int *__restrict__ rwvRow = rwv_vec + seqPtr[i]*Q*BDIM_X;

                unsigned int dcv   = M32KV;
                unsigned int xEv   = M32KV;
                unsigned int Dmaxv = M32KV;
                unsigned int xBv = ((unsigned int)xB << 16) |
                                   (0x0000FFFF & (unsigned int)xB);

                unsigned int __m = M[Q-1];
                unsigned int __d = D[Q-1];
                unsigned int __i = I[Q-1];

                // only the upper parts need to be shuffled
                __group_shfl_up<BDIM_X, M32KV>(__m, __d, __i);
                
                // move the received hi parts to lo and set hi to M[Q-1].lo;
                // tidx 0 is fine because it received [M32K, M32K]
                __m = (__m >> 16) | (M[Q-1] << 16);
                __d = (__d >> 16) | (D[Q-1] << 16);
                __i = (__i >> 16) | (I[Q-1] << 16);

                // M, I, D contains the values for previous i
                #pragma unroll
                for(int j = 0; j < Q; j++) {

                        unsigned int sv =  add_sat_s16x2(xBv, loc_BM[j]);  // twv_vec_BM[j*BDIM_X]);
                        sv = max_s16x2(sv, add_sat_s16x2(__m, loc_MM[j])); // twv_vec_MM[j*BDIM_X]));
                        sv = max_s16x2(sv, add_sat_s16x2(__i, loc_IM[j])); // twv_vec_IM[j*BDIM_X]));
                        sv = max_s16x2(sv, add_sat_s16x2(__d, loc_DM[j])); // twv_vec_DM[j*BDIM_X]));
                        sv = add_sat_s16x2(sv, rwvRow[j*BDIM_X]);

                        xEv = max_s16x2(xEv, sv);

                        __m = M[j];
                        __d = D[j];
                        __i = I[j];

                        M[j] = sv;
                        D[j] = dcv;

                        dcv = add_sat_s16x2(sv, loc_MD[j]); // twv_vec_MD[j*BDIM_X]);
                        Dmaxv = max_s16x2(Dmaxv, dcv);

                        I[j] = max_s16x2(add_sat_s16x2(__m, loc_MI[j]),  //twv_vec_MI[j*BDIM_X]),
                                         add_sat_s16x2(__i, loc_II[j])); //twv_vec_II[j*BDIM_X]));
                }

                //xE = esl_sse_hmax_epi16(xEv);
                xEv = __group_max_s16x2<BDIM_X>(xEv);
                short xE = max(short(xEv >> 16), short(xEv));

                // check eslERANGE error and in case exit
                //if (xE >= 32767) { *ret_sc = eslINFINITY; return eslERANGE; } // immediately detect overflow
                if (xE >= 32767) {
                        if (!tidx) {
                                score[seqId] = INFINITY;
                        }
                        return;
                }

                xN += locXw[P7O_N][P7O_LOOP];

                xC = max(xC + locXw[P7O_C][P7O_LOOP],
                         xE + locXw[P7O_E][P7O_MOVE]);

                xJ = max(xJ + locXw[P7O_J][P7O_LOOP],
                         xE + locXw[P7O_E][P7O_LOOP]);

                // this is used in the next iteration
                xB = max(xJ + locXw[P7O_J][P7O_MOVE],
                         xN + locXw[P7O_N][P7O_MOVE]);

                //Dmax = esl_sse_hmax_epi16(Dmaxv);
                Dmaxv = __group_max_s16x2<BDIM_X>(Dmaxv);
                // all threads have the same Dmax now

                //int Dmax = Dmaxv;
                short Dmax = max(short(Dmaxv >> 16), short(Dmaxv));

                if (Dmax + param.ddbound > xB) {

                        unsigned int recv = dcv;
                        __group_shfl_up<BDIM_X, M32KV>(recv);

                        dcv = (recv >> 16) | (dcv << 16);

                        #pragma unroll
                        for(int j = 0; j < Q; j++) {
                                
                                //const int tmp = max(dcv, D[j]);
                                const int tmp = max_s16x2(dcv, D[j]);

                                D[j] = tmp;
                                dcv = add_sat_s16x2(tmp, loc_DD[j]); //twv_vec_DD[j*BDIM_X]);
                        }

                        int j;
                        do {
                                unsigned int recv = dcv;
                                __group_shfl_up<BDIM_X, M32KV>(recv);

                                dcv = (recv >> 16) | (dcv << 16);
                        
                                #pragma unroll
                                for(j = 0; j < Q; j++) {

                                        int tmp = D[j];
                                        if (!__group_any<BDIM_X>(__vcmpgts2(dcv, tmp))) {
                                                break;
                                        }
                                        tmp = max_s16x2(dcv, tmp);

                                        D[j] = tmp;
                                        dcv = add_sat_s16x2(tmp, loc_DD[j]); //twv_vec_DD[j*BDIM_X]);
                                }
                        } while (j == Q);
                } else {
                        unsigned int recv = dcv;
                        __group_shfl_up<BDIM_X, M32KV>(recv);

                        dcv = (recv >> 16) | (dcv << 16);
                        D[0] = dcv;
                }
        }

        // tidx 0 has the updated xC value
        if (!tidx) {
                float sc = -INFINITY;
                if (xC > M32K) {
                        sc = float(xC) + float(locXw[P7O_C][P7O_MOVE]) - float(param.base);
                        sc = sc/param.scale - 3.0;
                }
                score[seqId] = sc;
        }

        return;
}
#endif

__global__ void Vit_finalize_k(const float mu,
                               const float lambda,
                               const double F2,
                               const long long nseq,
                               const long long *__restrict__ seqIds,
                               const float *__restrict__ biasScore,
                               const float *__restrict__ vitScore,
                               const double *__restrict__ P,
                                     long long *__restrict__ passNum,
                                     long long *__restrict__ passInd) {

        const long long tid = ((long long)blockIdx.x)*blockDim.x + threadIdx.x;

        if (tid >= nseq) {
                return;
        }
                
        const long long seqId = seqIds[tid];

        // P is addressed as seqIds[]
        if (P[tid] > F2) {
                const float seq_score = (vitScore[seqId] - biasScore[seqId]) / CONST_LOG2;
                const double p = esl_gumbel_surv_d(seq_score, mu, lambda);

                if (p > F2) {
                        return;
                }
        }

        unsigned long long n = atomicAdd((unsigned long long *)passNum, 1);
        passInd[n] = seqId;

        return;
}

template<int CURR_NTH, // old: vsize
         int CURR_NIT> //      nvec
void dispatchVit_kern(cuFilterCtx_t *ctx,
                      vit_param_t param,
                      double passThres,
                      long long *seqOff_d,
                      unsigned char *seqBuf_d,
                      oprofile_t *op,
                      cudaStream_t stream) {

        static_assert(CURR_NTH >= MIN_NTH && CURR_NTH <= MAX_NTH);
        static_assert(CURR_NIT >= MIN_NIT && CURR_NIT <= MAX_NIT);

#ifndef USE_S16X2_VERSION
        const int nth = op->vitVSize; // nth
#else
        const int nth = op->vitVSize/2; // nth
#endif
        const int nit = op->vitNVec;  // nit

        if (nth == CURR_NTH && nit == CURR_NIT) {

                constexpr int BX = CURR_NTH;
                constexpr int BY = (CURR_NTH <= WARP_SIZE) ? NTHREAD/CURR_NTH : 1;

                const long long biasPassNum = ctx->biasPassNum_h[0];

                const dim3 block(BX, BY);
                const dim3 grid(DIV_UP(biasPassNum, block.y));

                //const size_t shmem = sizeof(int)*nth*nit*3 * block.y; // short(MMX, DMX, IMX)*warp
                //printf("nth: %d, nit: %d, block.y: %u\n", nth, nit, block.y);
                //printf("shmem size: %zu\n", shmem);

                Vit_k<BX, BY, CURR_NIT>
                       <<<grid, block, 0, stream>>>(param,
                                                    biasPassNum,
                                                    ctx->biasPassInd_d,
                                                    seqOff_d, seqBuf_d,
                                                    op->rwv_d,
                                                    op->twv_BM_d, op->twv_MM_d,
                                                    op->twv_IM_d, op->twv_DM_d,
                                                    op->twv_MD_d, op->twv_MI_d,
                                                    op->twv_II_d, op->twv_DD_d,
                                                    passThres,
                                                    ctx->P_d,
                                                    ctx->vitScore_d);
                CHECK_ERROR("Vit_k");
                return;
        }

        constexpr int NEXT_NIT = (CURR_NIT == MAX_NIT) ? MIN_NIT    : CURR_NIT+1;
        constexpr int NEXT_NTH = (CURR_NIT == MAX_NIT) ? CURR_NTH*2 : CURR_NTH;

        // CURR_NTH runs slower
        if constexpr(NEXT_NTH <= MAX_NTH) {

                dispatchVit_kern<NEXT_NTH, NEXT_NIT>(ctx, param, passThres, seqOff_d, seqBuf_d, op, stream);
                return;
        }

        fprintf(stderr, "%s:%d: error unsupported no. of threads (%d) or iterations (%d)\n", __func__, __LINE__, nth, nit);
        exit(EXIT_FAILURE);
}

int getBestNthPerSeq_Vit_k(int M) {

#ifdef USE_S16X2_VERSION
        M = DIV_UP(M, 2);
#endif
        int ret_nth = 0;

        if (M <= MIN_NTH) {
                ret_nth = MIN_NTH;
        }
        if (!ret_nth) {
                // privilege nth = 32, if possible
                int nit_32 = DIV_UP(M, WARP_SIZE);
                if (nit_32 >= MIN_NIT && nit_32 <= MAX_NIT) {
                        ret_nth = WARP_SIZE;
                }
        }
        if (!ret_nth) {
                // largest power of two < 32 where nit == 2
                for(int nth = WARP_SIZE/2; nth >= MIN_NTH; nth /= 2) {
                        if (DIV_UP(M, nth) == 2) {
                                ret_nth = nth;
                                break;
                        }
                }
        }
        if (!ret_nth) {
                // fallback: smallest power of two x such that MIN_NIT <= ceil(M/x) <= MAX_NIT
                int min_nth = DIV_UP(M, MAX_NIT);
                int min_nth_pow2 = next_pow2(min_nth);

                if (DIV_UP(M, min_nth_pow2) >= MIN_NIT) {
                        ret_nth = min_nth_pow2;
                }
        }
        if (!ret_nth) {
                fprintf(stderr,
                        "%s:%d: error during heuristic for Viterbi vector size! "
                        "No valid power of two exists for M: %d, MIN_NIT: %d, MAX_NIT: %d\n",
                        __FILE__, __LINE__, M, MIN_NIT, MAX_NIT);
                exit(EXIT_FAILURE);
        }
#ifdef USE_S16X2_VERSION
        ret_nth *= 2;
#endif
        return ret_nth;
}

void cuVitFilter(cuFilterCtx_t *ctx,
                 oprofile_t *op,
                 double passThres,
                 long long *seqOff_d,
                 unsigned char *seqBuf_d,
                 cudaStream_t stream) {

        if (!ctx || !op || !seqOff_d || !seqBuf_d) {
                fprintf(stderr,
                        "%s:%d: error one or more parameters are invalid (ctx: "
                        "%p, seqOff_d: %p, seqBuf_d: %p, op: %p\n",
                        __func__, __LINE__, ctx, seqOff_d, seqBuf_d, op);
                exit(EXIT_FAILURE);
        }

        if (ctx->biasPassNum_h[0] > ctx->maxSeqNum) {
                fprintf(stderr,
                        "%s:%d: error, no. of sequences (%lld) larger than "
                        "the maximum supported by context (%lld)\n",
                        __func__, __LINE__, ctx->biasPassNum_h[0], ctx->maxSeqNum);
                exit(EXIT_FAILURE);
        }

        if (!ctx->biasPassNum_h[0]) {
                ctx->vitPassNum_h[0] = 0;
                return;
        }

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(ctx->device));

        const int vsize = op->vitVSize;
        if (vsize <= 0 || (vsize & (vsize-1))) {
                fprintf(stderr,
                        "%s:%d: error, vsize is either <= 0 or not a power of 2! (%d)\n",
                        __func__, __LINE__, vsize);
                exit(EXIT_FAILURE);
        }
        //const int nvec = op->vitNVec;

        vit_param_t param;
        param.base = op->base_w;
        param.scale = op->scale_w;
        param.ddbound = op->ddbound_w;

        dispatchVit_kern<MIN_NTH, MIN_NIT>(ctx, param, passThres, seqOff_d, seqBuf_d, op, stream);
#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *biasPassInd_h = (long long *)malloc(sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(biasPassInd_h,
                              ctx->biasPassInd_d,
                              sizeof(*biasPassInd_h)*ctx->biasPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(biasPassInd_h, biasPassInd_h+ctx->biasPassNum_h[0]);

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->vitScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("viterbi_scores.txt", "w");
        for(int i = 0; i < ctx->biasPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %f\n", biasPassInd_h[i], score_h[biasPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(biasPassInd_h);
#endif

        CHECK_CUDA(cudaMemsetAsync(ctx->vitPassNum_d, 0, sizeof(*ctx->vitPassNum_d), stream));

        const int nth = NTHREAD;
        const int nbl = DIV_UP(ctx->biasPassNum_h[0], NTHREAD);

        // now apply the gumbel survivor function to all scores
        // to find the sequences that pass the Viterbi filter 
        Vit_finalize_k<<<nbl, nth, 0, stream>>>(op->vitMU,
                                                op->vitLAMBDA,
                                                passThres,
                                                ctx->biasPassNum_h[0],
                                                ctx->biasPassInd_d,
                                                ctx->biasScore_d,
                                                ctx->vitScore_d,
                                                ctx->P_d,
                                                ctx->vitPassNum_d,
                                                ctx->vitPassInd_d);
        CHECK_ERROR("Vit_finalize_k");

        CHECK_CUDA(cudaMemcpyAsync(ctx->vitPassNum_h,
                                   ctx->vitPassNum_d,
                                   sizeof(*ctx->vitPassNum_h),
                                   cudaMemcpyDeviceToHost,
                                   stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
#if 0
        CHECK_CUDA(cudaStreamSynchronize(stream));

        long long *vitPassInd_h = (long long *)malloc(sizeof(*vitPassInd_h)*ctx->vitPassNum_h[0]);
        CHECK_CUDA(cudaMemcpy(vitPassInd_h,
                              ctx->vitPassInd_d,
                              sizeof(*vitPassInd_h)*ctx->vitPassNum_h[0],
                              cudaMemcpyDeviceToHost));

        std::sort(vitPassInd_h, vitPassInd_h+ctx->vitPassNum_h[0]);

        float *score_h = (float *)malloc(sizeof(*score_h)*ctx->maxSeqNum);
        CHECK_CUDA(cudaMemcpy(score_h,
                              ctx->vitScore_d,
                              sizeof(*score_h)*ctx->maxSeqNum,
                              cudaMemcpyDeviceToHost));

        FILE *fp = fopen("viterbi_pass_scores.txt", "w");
        for(int i = 0; i < ctx->vitPassNum_h[0]; i++) {
                fprintf(fp, "%lld: %f\n", vitPassInd_h[i], score_h[vitPassInd_h[i]]);
        }
        fclose(fp);
        free(score_h);
        free(vitPassInd_h);
#endif
        CHECK_CUDA(cudaSetDevice(prevDev));

        return;
}
