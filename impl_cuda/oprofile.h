/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __OPROFILE_H__
#define __OPROFILE_H__

#include <cuda_runtime.h>

#define AMINO_K (20)
#define AMINO_KP (29)
#define AMINO_ALPH ("ACDEFGHIKLMNPQRSTVWY-BJZOUX*~")

// Quoted from Easel's esl_alphabet.h (BSD 2-Clause, see NOTICE)
/* In the tests below, remember the rules of order in internal alphabets:
 *   Canonical alphabet   Gap   Degeneracies   Any    None    Missing
 *        0..K-1           K      K+1..Kp-4   (Kp-3)  (Kp-2)   (Kp-1)
 *         ACGT            -     RYMKSWHBVD     N       *        ~           DNA: K=4  Kp=18
 *  ACDEFGHIKLMNPQRSTVWY   -        BJZOU       X       *        ~       protein: K=20 Kp=29
 *
 * ESL_DSQ is an unsigned 8-bit type, so don't test for >= 0 or compilers will complain.
 */

#define MAX_ALPH_NAME_LEN (16)

#define IS_RESIDUE(x)     ((x) < AMINO_K || ((x) > AMINO_K && (x) < AMINO_KP-2))

#define CONST_LOG2  (0.69314718055994529)
#define CONST_LOG2R (1.44269504088896341)

#define BG_MODEL_M (2)

#define MAX_MODEL_SIZE (8192)

// for Viterbi
enum {
        P7H_MM = 0,
        P7H_MI = 1,
        P7H_MD = 2,
        P7H_IM = 3,
        P7H_II = 4,
        P7H_DM = 5,
        P7H_DD = 6
};
#define HMM_NTRANS (7)

enum {
        P7P_MM = 0,
        P7P_IM = 1,
        P7P_DM = 2,
        P7P_BM = 3,
        P7P_MD = 4,
        P7P_DD = 5,
        P7P_MI = 6,
        P7P_II = 7,
};
#define P7P_NTRANS  (8)

enum {
        P7O_BM = 0,
        P7O_MM = 1,
        P7O_IM = 2,
        P7O_DM = 3,
        P7O_MD = 4,
        P7O_MI = 5,
        P7O_II = 6,
        P7O_DD = 7
};
#define P7O_NTRANS  (8)

enum {
        P7O_E = 0,
        P7O_N = 1,
        P7O_J = 2,
        P7O_C = 3
};
#define P7O_NXSTATES (4)

enum {
        P7O_MOVE=0,
        P7O_LOOP=1
};
#define P7O_NXTRANS  (2)

enum {
        P7X_E = 0,
        P7X_N = 1,
        P7X_J = 2,
        P7X_B = 3,
        P7X_C = 4,
        P7X_SCALE = 5
};
#define P7X_NXCELLS (6)

typedef struct {

        int M;
        int K;
        int Kp;

        size_t totalMem_alloc;
        size_t totalMem_sz;
        unsigned char *totalMem_d;

        // BEGIN of SSV/MSV filter data
        
        // common to both SSV and MSV
        float scale_b;
        unsigned char bias_b;
        unsigned char base_b;

        unsigned char tbm_b;
        unsigned char tec_b;

        // matrices, each one has Kp rows and nvec
        // columns of uchar vectors of size vsize

        // for SSV
        int ssvNVec;  // number of vectors per row
        int ssvVSize; // number of uchars per vector

        size_t sbv_sz;
        unsigned char *sbv_d;

        // for MSV
        int msvNVec;  // number of vectors per row
        int msvVSize; // number of uchars per vector

        size_t rbv_sz;
        unsigned char *rbv_d;

        float msvMU;
        float msvLAMBDA;

        // END of SSV/MSV filter data


        // BEGIN of Bias filter data
        // P7_BG data used by p7_bg_FilterScore()
        float *bg_fhmm_e_d; // unused for now
        float *bg_fhmm_eo_d;
        float *bg_fhmm_pi_d;

        size_t bg_fhmm_e_sz;
        size_t bg_fhmm_eo_sz;
        size_t bg_fhmm_pi_sz;

        float biasMU;
        float biasLAMBDA;
        // END of Bias filter data


        // BEGIN of Viterbi filter data
        float scale_w;
        short base_w;
        short ddbound_w;

        int vitNVec;  // number of vectors per row
        int vitVSize; // number of shorts per vector

        size_t rwv_sz;
        short *rwv_d;

        size_t twv_sz;
        short *twv_BM_d;
        short *twv_MM_d;
        short *twv_IM_d;
        short *twv_DM_d;
        short *twv_MD_d;
        short *twv_MI_d;
        short *twv_II_d;
        short *twv_DD_d;

        float vitMU;
        float vitLAMBDA;
        // END of Viterbi filter data
        
        
        // BEGIN of Forward filter data
        int fwdNVec;  // number of vectors per row
        int fwdVSize; // number of floats per vector

        size_t rfv_sz;
        float *rfv_d;

        size_t tfv_sz;
        float *tfv_BM_d;
        float *tfv_MM_d;
        float *tfv_IM_d;
        float *tfv_DM_d;
        float *tfv_MD_d;
        float *tfv_MI_d;
        float *tfv_II_d;
        float *tfv_DD_d;

        float fwdTAU;
        float fwdLAMBDA;
        // END of Forward filter data

        // BEGIN of Backward filter data
        //int bckNVec;  // number of vectors per row
        //int bckVSize; // number of floats per vector
        // END of Backward filter data

} oprofile_t;

#include "cuFilter.h"
#include "cuMSV.h"
#include "cuBias.h"
#include "cuVit.h"
#include "cuFwd.h"
#include "cuBck.h"

#if !defined __CUDACC__
#include "hmmer.h"

#ifdef __cplusplus
extern "C" {
#endif

#if 0
oprofile_t *optProfileGet_from_p7Opt(int ndevice, int *devices, P7_OPROFILE *p7_op);
#endif
void optProfileDestroy(oprofile_t *op);

void optProfileInit(int device);
void optProfileDev_SetEmpty(int device, size_t init_size, oprofile_t *op);
void optProfileHostToDev(int device, oprofile_t *op_h, oprofile_t *op_d, cudaStream_t stream);
void optProfileDestroyHost(oprofile_t *op);
void optProfileDestroyDev(oprofile_t *op);

void optProfile_from_p7Opt_getSize(P7_OPROFILE *p7_op, oprofile_t *op);
void optProfile_from_p7Opt_convert_extmem(P7_OPROFILE *p7_op, oprofile_t *op, unsigned char *mem);
void optProfileGetHost_from_p7Opt(P7_OPROFILE *p7_op, oprofile_t *op);

#ifdef __cplusplus
}
#endif

#endif

#endif
