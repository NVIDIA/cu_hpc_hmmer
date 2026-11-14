/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cudamacro.h"
#include "utils.h"
#include "global.h"

#include "hmmer.h"

#include "oprofile.h"

#define __OFFSET_ADDR(a,n)   (((unsigned char *)(a)) + (n))
#define __NMULT_256(a)   ((((a)+255)/256)*256)

#define LINR_2_STRD(x, nvec, vsize) (((x)%(nvec))*(vsize) + ((x)/(nvec)))
#define STRD_2_LINR(x, nvec, vsize) (((x)%(vsize))*(nvec) + ((x)/(vsize)))

const int degenMapAmino[AMINO_KP][AMINO_K] = {{1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                                              {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}};

const float bckg_amino_freq[] = {0.0787945,   /* A */
                                 0.0151600,   /* C */
                                 0.0535222,   /* D */
                                 0.0668298,   /* E */
                                 0.0397062,   /* F */
                                 0.0695071,   /* G */
                                 0.0229198,   /* H */
                                 0.0590092,   /* I */
                                 0.0594422,   /* K */
                                 0.0963728,   /* L */
                                 0.0237718,   /* M */
                                 0.0414386,   /* N */
                                 0.0482904,   /* P */
                                 0.0395639,   /* Q */
                                 0.0540978,   /* R */
                                 0.0683364,   /* S */
                                 0.0540687,   /* T */
                                 0.0673417,   /* V */
                                 0.0114135,   /* W */
                                 0.0304133};  /* Y */

static int vsizeTablesInited = 0;

static int vsizeTableSSV[MAX_MODEL_SIZE+1];
static int vsizeTableMSV[MAX_MODEL_SIZE+1];
static int vsizeTableVit[MAX_MODEL_SIZE+1];
static int vsizeTableFwd[MAX_MODEL_SIZE+1];

// vector size heuristic for SSV/MSV
static void compTableSSV() {
        
        memset(vsizeTableSSV, 0, sizeof(vsizeTableSSV));

        for(int M = 1; M <= MAX_MODEL_SIZE; M++) {
                vsizeTableSSV[M] = getBestVsizePerSeq_SSV_k(M);
        }
        return;
}

static void compTableMSV() {
        
        memset(vsizeTableMSV, 0, sizeof(vsizeTableMSV));

        for(int M = 1; M <= MAX_MODEL_SIZE; M++) {
                vsizeTableMSV[M] = getBestVsizePerSeq_MSV_k(M);
        }
        return;
}

// vector size heuristic for Viterbi
static void compTableVit() {

        memset(vsizeTableVit, 0, sizeof(vsizeTableVit));

        for(int M = 1; M <= MAX_MODEL_SIZE; M++) {
                vsizeTableVit[M] = getBestNthPerSeq_Vit_k(M);
        }
        return;
}

// vector size heuristic for Forward/Backward
static void compTableFwd() {

        memset(vsizeTableFwd, 0, sizeof(vsizeTableFwd));

        for(int M = 1; M <= MAX_MODEL_SIZE; M++) {
                vsizeTableFwd[M] = getBestNthPerSeq_Fwd_k(M);
        }
        return;
}

static void getsizeSSV(P7_OPROFILE *p7_op, oprofile_t *p) {
        
        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either model or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        const int Kp = p7_op->abc->Kp;

        const int vsize = vsizeTableSSV[M];
        const int nvec = DIV_UP(M, vsize);

        p->ssvVSize = vsize;
        p->ssvNVec = nvec;

        p->sbv_sz = sizeof(*p->sbv_d)*Kp*vsize*nvec;

        return;
}

static void convertSSV(P7_OPROFILE *p7_op, oprofile_t *p) {

        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either p7_op or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        const int Kp = p7_op->abc->Kp;

        const int vsize = p->ssvVSize;
        const int nvec  = p->ssvNVec;

        unsigned char *sbv_h = p->sbv_d;
#if 0
        const float *rsc = model->rsc;

        float sigmaMax = -INFINITY;
        for(int i = 0; i < Kp; i++) {
                for(int j = 1; j < M+1; j++) {
                        sigmaMax = max(sigmaMax, rsc[i*(M+1) + j]);
                }
        }

        p->scale_b = 3.0 / CONST_LOG2;
        p->base_b  = 190;
        p->bias_b  = unbiased_byteify(p, -1.0*sigmaMax);

        p->tbm_b = unbiased_byteify(p, logf(2.0f / (M*(M+1))));
        p->tec_b = unbiased_byteify(p, logf(0.5f));
#else
        p->scale_b = p7_op->scale_b;
        p->base_b  = p7_op->base_b;
        p->bias_b  = p7_op->bias_b;
        p->tbm_b = p7_op->tbm_b;
        p->tec_b = p7_op->tec_b;
#endif

        //printf("%s: max:   %12.8f\n", __func__, sigmaMax);
        //printf("%s: scale_b: %f\n", __func__, p->scale_b);
        //printf("%s: bias_b:  %3u\n", __func__, p->bias_b);
        //printf("%s: base_b:  %3u\n", __func__, p->base_b);

        // no conversion, just read from p7_op->[rbv, sbv]
        for(int i = 0; i < Kp; i++) {

                const unsigned char *__srcPtrS = (unsigned char *)p7_op->sbv[i];
                      unsigned char *__dstPtrS = sbv_h + i*(vsize*nvec);

                for(int j = 0; j < nvec; j++) {
                        for(int k = 0; k < vsize; k++) {

                                const int dstOff = j*vsize + k;
                                const int linOff = STRD_2_LINR(dstOff, nvec, vsize);

                                if (linOff < M) {
                                        const int srcOff = LINR_2_STRD(linOff, p7_op->allocQ16, 16);
                                        __dstPtrS[dstOff] = __srcPtrS[srcOff];
                                } else {
                                        __dstPtrS[dstOff] = MAX(0, MIN(p->bias_b+127 - 255, 255)) ^ 127;
                                }
                        }
                }
        }

        //p->msvMU     = p7_op->evparam[p7_MMU];
        //p->msvLAMBDA = p7_op->evparam[p7_MLAMBDA];
#if 0
        printf("sbv_h:\n");
        for(int i = 0; i < Kp; i++) {
                printf("sbv[%2d]:", i);
                for(int j = 0; j < M; j++) {
                        printf(" %3d", sbv_h[i*vsize*nvec + (j%nvec)*vsize + (j/nvec)]);
                }
                printf("\n");
        }
        
        printf("sbv_h strided:\n");
        for(int i = 0; i < Kp; i++) {
                printf("sbv[%2d]:", i);
                for(int j = 0; j < M; j++) {
                        printf(" %3d", sbv_h[i*vsize*nvec + j]);
                }
                printf("\n");
         }
#endif
        return;
}
static void getsizeMSV(P7_OPROFILE *p7_op, oprofile_t *p) {
        
        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either model or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        const int Kp = p7_op->abc->Kp;

        const int vsize = vsizeTableMSV[M];
        const int nvec = DIV_UP(M, vsize);

        p->msvVSize = vsize;
        p->msvNVec = nvec;

        p->rbv_sz = sizeof(*p->rbv_d)*Kp*vsize*nvec;

        return;
}

static void convertMSV(P7_OPROFILE *p7_op, oprofile_t *p) {

        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either p7_op or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        const int Kp = p7_op->abc->Kp;

        const int vsize = p->msvVSize;
        const int nvec  = p->msvNVec;

        unsigned char *rbv_h = p->rbv_d;
#if 0
        const float *rsc = model->rsc;

        float sigmaMax = -INFINITY;
        for(int i = 0; i < Kp; i++) {
                for(int j = 1; j < M+1; j++) {
                        sigmaMax = max(sigmaMax, rsc[i*(M+1) + j]);
                }
        }

        p->scale_b = 3.0 / CONST_LOG2;
        p->base_b  = 190;
        p->bias_b  = unbiased_byteify(p, -1.0*sigmaMax);

        p->tbm_b = unbiased_byteify(p, logf(2.0f / (M*(M+1))));
        p->tec_b = unbiased_byteify(p, logf(0.5f));
#else

        // set in convertSSV(), same values for SSV and MSV
        //p->scale_b = p7_op->scale_b;
        //p->base_b  = p7_op->base_b;
        //p->bias_b  = p7_op->bias_b;
        //p->tbm_b = p7_op->tbm_b;
        //p->tec_b = p7_op->tec_b;
#endif
        //printf("%s: scale_b: %f\n", __func__, p->scale_b);
        //printf("%s: bias_b:  %3u\n", __func__, p->bias_b);
        //printf("%s: base_b:  %3u\n", __func__, p->base_b);

        // no conversion, just read from p7_op->[rbv, sbv]
        for(int i = 0; i < Kp; i++) {

                const unsigned char *__srcPtrR = (unsigned char *)p7_op->rbv[i];
                      unsigned char *__dstPtrR = rbv_h + i*(vsize*nvec);

                for(int j = 0; j < nvec; j++) {
                        for(int k = 0; k < vsize; k++) {

                                const int dstOff = j*vsize + k;
                                const int linOff = STRD_2_LINR(dstOff, nvec, vsize);

                                if (linOff < M) {
                                        const int srcOff = LINR_2_STRD(linOff, p7_op->allocQ16, 16);
                                        __dstPtrR[dstOff] = __srcPtrR[srcOff];
                                } else {
                                        __dstPtrR[dstOff] = 255;
                                }
                        }
                }
        }

        p->msvMU     = p7_op->evparam[p7_MMU];
        p->msvLAMBDA = p7_op->evparam[p7_MLAMBDA];
#if 0
        printf("rbv_h:\n");
        for(int i = 0; i < Kp; i++) {
                printf("rbv[%2d]:", i);
                for(int j = 0; j < M; j++) {
                        printf(" %3d", rbv_h[i*vsize*nvec + (j%nvec)*vsize + (j/nvec)]);
                }
                printf("\n");
        }

        printf("sbv_h:\n");
        for(int i = 0; i < Kp; i++) {
                printf("sbv[%2d]:", i);
                for(int j = 0; j < M; j++) {
                        printf(" %3d", sbv_h[i*vsize*nvec + (j%nvec)*vsize + (j/nvec)]);
                }
                printf("\n");
        }
        
        printf("sbv_h strided:\n");
        for(int i = 0; i < Kp; i++) {
                printf("sbv[%2d]:", i);
                for(int j = 0; j < M; j++) {
                        printf(" %3d", sbv_h[i*vsize*nvec + j]);
                }
                printf("\n");
         }
#endif
        return;
}

static void getsizeBias(P7_OPROFILE *p7_op, oprofile_t *p) {
        
        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either model or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int K = p7_op->abc->K;
        const int Kp = p7_op->abc->Kp;

        p->bg_fhmm_e_sz  = sizeof(*p->bg_fhmm_e_d)*BG_MODEL_M*K;
        p->bg_fhmm_eo_sz = sizeof(*p->bg_fhmm_eo_d)*Kp*BG_MODEL_M;
        p->bg_fhmm_pi_sz = sizeof(*p->bg_fhmm_pi_d)*(BG_MODEL_M+1);

        return;
}

static void convertBias(P7_OPROFILE *p7_op, oprofile_t *p) {

        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either p7_op or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        //const int M = model->M;
        const int K = p7_op->abc->K;
        const int Kp = p7_op->abc->Kp;

        float *bg_fhmm_e_h  = p->bg_fhmm_e_d;  //(float *)Malloc(p->bg_fhmm_e_sz);
        float *bg_fhmm_eo_h = p->bg_fhmm_eo_d; //(float *)Malloc(p->bg_fhmm_eo_sz);
        float *bg_fhmm_pi_h = p->bg_fhmm_pi_d; //(float *)Malloc(p->bg_fhmm_pi_sz);

        //memcpy(bg_fhmm_e_h,   model->bg_freq, sizeof(*bg_fhmm_e_h)*K);
        //memcpy(bg_fhmm_e_h+K, model->compo,   sizeof(*bg_fhmm_e_h)*K);
        memcpy(bg_fhmm_e_h, bckg_amino_freq, sizeof(*bg_fhmm_e_h)*K);
        memcpy(bg_fhmm_e_h+K, p7_op->compo, sizeof(*bg_fhmm_e_h)*K);

        // hammered in p7_bg_SetFilter() at p7_bg.c:429
        bg_fhmm_pi_h[0] = 0.999;
        bg_fhmm_pi_h[1] = 0.001;
        bg_fhmm_pi_h[2] = 0;


        // bg_fhmm_eo_h set as in esl_hmm_Configure() at ../easel/esl_hmm.c:118
        for (int i = 0; i < K; i++) {
                for (int j = 0; j < BG_MODEL_M; j++) {
                        //bg_fhmm_eo_h[i*BG_MODEL_M + j] = bg_fhmm_e_h[j*K + i] / model->bg_freq[i];
                        bg_fhmm_eo_h[i*BG_MODEL_M + j] = bg_fhmm_e_h[j*K + i] / bckg_amino_freq[i];
                }
        }

        for (int j = 0; j < BG_MODEL_M; j++) {                           
                /* -,*,~: treat as X */
                bg_fhmm_eo_h[     K*BG_MODEL_M + j] = 1.0;   /* gap char          */
                bg_fhmm_eo_h[(Kp-2)*BG_MODEL_M + j] = 1.0;   /* nonresidue        */
                bg_fhmm_eo_h[(Kp-1)*BG_MODEL_M + j] = 1.0;   /* missing data char */
        }

        for (int i = K+1; i <= Kp-3; i++) {
                for (int j = 0; j < BG_MODEL_M; j++) {

                        float denom = 0.0f;

                        bg_fhmm_eo_h[i*BG_MODEL_M + j] = 0.0f;

                        for (int k = 0; k < K; k++) { 
                                if (degenMapAmino[i][k]) {
                                        //denom += model->bg_freq[k];
                                        denom += bckg_amino_freq[k];
                                        bg_fhmm_eo_h[i*BG_MODEL_M + j] += bg_fhmm_e_h[j*K + k];  
                                }
                        }
                        bg_fhmm_eo_h[i*BG_MODEL_M + j] = ((denom > 0.0f) ? bg_fhmm_eo_h[i*BG_MODEL_M + j] / denom : 0.0f);
                }
        }
        
        p->biasMU     = p7_op->evparam[p7_MMU];
        p->biasLAMBDA = p7_op->evparam[p7_MLAMBDA];
#if 0
        printf("bg_fhmm_pi:");
        for(int i = 0; i <= BG_MODEL_M; i++) {
                printf(" %f", bg_fhmm_pi_h[i]);
        }
        printf("\n");
        
        printf("bg_fhmm_e:\n");
        for(int i = 0; i < BG_MODEL_M; i++) {
                for(int j = 0; j < K; j++) {
                        printf(" %f", bg_fhmm_e_h[i*K + j]);
                }
                printf("\n");
        }
        printf("\n");
        
        printf("bg_fhmm_eo:\n");
        for(int i = 0; i < Kp; i++) {
                for(int j = 0; j < BG_MODEL_M; j++) {
                        printf(" %f", bg_fhmm_eo_h[i*BG_MODEL_M + j]);
                }
                printf("\n");
        }
#endif
        return;
}

static void getsizeVit(P7_OPROFILE *p7_op, oprofile_t *p) {
        
        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either model or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        const int Kp = p7_op->abc->Kp;

        const int vsize = vsizeTableVit[M]; //8;
        const int nvec = MAX(2,DIV_UP(M, vsize));

        //printf("M: %d, vsize: %d, nvec: %d\n", M, vsize, nvec);

        p->vitVSize = vsize;
        p->vitNVec = nvec;

        p->rwv_sz = sizeof(*p->rwv_d)*Kp*vsize*nvec;
        p->twv_sz = sizeof(*p->twv_BM_d)*vsize*nvec;

        return;
}

static void convertVit(P7_OPROFILE *p7_op, oprofile_t *p) {

        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either p7_op or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        const int Kp = p7_op->abc->Kp;

        // Viterbi filter data

        const int vsize = p->vitVSize;
        const int nvec  = p->vitNVec;

        short *rwv_h    = p->rwv_d;
                                     
        short *twv_BM_h = p->twv_BM_d;
        short *twv_MM_h = p->twv_MM_d;
        short *twv_IM_h = p->twv_IM_d;
        short *twv_DM_h = p->twv_DM_d;
        short *twv_MD_h = p->twv_MD_d;
        short *twv_MI_h = p->twv_MI_d;
        short *twv_II_h = p->twv_II_d;
        short *twv_DD_h = p->twv_DD_d;
#if 0
        p->scale_w = 500.0 / CONST_LOG2;
        p->base_w  = 12000;
        p->ddbound_w = -32768;
        for(int i = 2; i < M-1; i++) {
                int ddtmp = (int)wordify(p, model->tsc[i*P7P_NTRANS + P7P_DD]);
                ddtmp    += (int)wordify(p, model->tsc[(i+1)*P7P_NTRANS + P7P_DM]);
                ddtmp    -= (int)wordify(p, model->tsc[(i+1)*P7P_NTRANS + P7P_BM]);
                p->ddbound_w = MAX(p->ddbound_w, ddtmp);
        }
#else
        p->scale_w = p7_op->scale_w;
        p->base_w  = p7_op->base_w;
        p->ddbound_w = p7_op->ddbound_w;
#endif
        // now fill the separated transitions buffers
        short *__srcPtr = (short *)p7_op->twv;

        for(int i = 0; i < nvec; i++) {
                for(int j = 0; j < vsize; j++) {
                                
                        const int linOff = STRD_2_LINR(i*vsize + j, nvec, vsize);
                        if (linOff < M) {
                                // LINR_2_STRD(x, nvec, vsize) (((x)%(nvec))*(vsize*7*8) + ((x)/(nvec)))
                                //const int srcOff =  (linOff%p7_op->allocQ8nvec)*(8 * 7*8) + (linOff/p7_op->allocQ8nvec); //LINR_2_STRD(linOff, p7_op->allocQ8, 8) * 7*8;
                                const int srcVec =  linOff % p7_op->allocQ8;
                                const int srcLoc =  linOff / p7_op->allocQ8;

                                twv_BM_h[i*vsize + j] = __srcPtr[srcVec*8*7 +  0 + srcLoc];
                                twv_MM_h[i*vsize + j] = __srcPtr[srcVec*8*7 +  8 + srcLoc];
                                twv_IM_h[i*vsize + j] = __srcPtr[srcVec*8*7 + 16 + srcLoc];
                                twv_DM_h[i*vsize + j] = __srcPtr[srcVec*8*7 + 24 + srcLoc];
                                twv_MD_h[i*vsize + j] = __srcPtr[srcVec*8*7 + 32 + srcLoc];
                                twv_MI_h[i*vsize + j] = __srcPtr[srcVec*8*7 + 40 + srcLoc];
                                twv_II_h[i*vsize + j] = __srcPtr[srcVec*8*7 + 48 + srcLoc];
                                twv_DD_h[i*vsize + j] = __srcPtr[p7_op->allocQ8*8*7 + srcVec*8 + srcLoc];

                        } else {
                                twv_BM_h[i*vsize + j] = -32768;
                                twv_MM_h[i*vsize + j] = -32768;
                                twv_IM_h[i*vsize + j] = -32768;
                                twv_DM_h[i*vsize + j] = -32768;
                                twv_MD_h[i*vsize + j] = -32768;
                                twv_MI_h[i*vsize + j] = -32768;
                                twv_II_h[i*vsize + j] = -32768;
                                twv_DD_h[i*vsize + j] = -32768;
                        }

                }
        }

        for(int i = 0; i < Kp; i++) {

                const short *__srcPtr = (short *)p7_op->rwv[i];
                      short *__dstPtr = rwv_h + i*(vsize*nvec);

                for(int j = 0; j < nvec; j++) {
                        for(int k = 0; k < vsize; k++) {

                                const int dstOff = j*vsize + k;
                                const int linOff = STRD_2_LINR(dstOff, nvec, vsize);

                                if (linOff < p7_op->M) {
                                        const int srcOff = LINR_2_STRD(linOff, p7_op->allocQ8, 8);

                                        __dstPtr[dstOff] = __srcPtr[srcOff];
                                } else {
                                        __dstPtr[dstOff] = -32768;
                                }
                        }
                }
        }

        p->vitMU     = p7_op->evparam[p7_VMU];
        p->vitLAMBDA = p7_op->evparam[p7_VLAMBDA];
#if 0
        printf("base_w: %d\n", p->base_w);
        printf("ddbound_w: %d\n", p->ddbound_w);
        printf("scale_w: %f\n", p->scale_w);

        printf("twv separated:\n");
        for(int i = 0; i < nvec; i++) {

                printf("twv[%2d]:\n", i);
                for(int j = 0; j < P7O_NTRANS-1; j++) {
                        short *src = NULL;
                        switch (j) {
                                case P7O_BM: src = twv_BM_h; break;
                                case P7O_MM: src = twv_MM_h; break;
                                case P7O_IM: src = twv_IM_h; break;
                                case P7O_DM: src = twv_DM_h; break;
                                case P7O_MD: src = twv_MD_h; break;
                                case P7O_MI: src = twv_MI_h; break;
                                case P7O_II: src = twv_II_h; break;
                                //case P7O_DD: src = twv_DD_h; break;
                        }
                        for(int k = 0; k < vsize; k++) {
                                printf(" %6d", src[i*vsize + k]);
                        }
                        printf("\n");
                }
                printf("\n");
        }
        printf("twv[DD]:\n");
        for(int i = 0; i < nvec; i++) {
                for(int j = 0; j < vsize; j++) {
                        printf(" %6d", twv_DD_h[i*vsize + j]);
                }
                printf("\n");
        }

        printf("rwv:\n");
        for(int i = 0; i < Kp; i++) {
                printf("rwv[%2d]:", i);
                for(int j = 0; j < M; j++) {
                        printf(" %6d", rwv_h[i*vsize*nvec + (j%nvec)*vsize + (j/nvec)]);
                }
                printf("\n");
        }
        
        printf("rwv strided:\n");
        for(int i = 0; i < Kp; i++) {
                printf("rwv[%2d]:", i);
                for(int j = 0; j < nvec; j++) {
                        for(int k = 0; k < vsize; k++) {
                                printf(" %6d", rwv_h[i*vsize*nvec + j*vsize + k]);
                        }
                }
                printf("\n");
        }
#endif
        return;
}

static void getsizeFwd(P7_OPROFILE *p7_op, oprofile_t *p) {
        
        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either model or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        const int Kp = p7_op->abc->Kp;

        const int vsize = vsizeTableFwd[M]; //4
        const int nvec = MAX(2,DIV_UP(M, vsize));

        //printf("M: %d, vsize: %d, nvec: %d\n", M, vsize, nvec); fflush(stdout);

        p->fwdVSize = vsize;
        p->fwdNVec = nvec;

        p->rfv_sz = sizeof(*p->rfv_d)*Kp*vsize*nvec;
        p->tfv_sz = sizeof(*p->tfv_BM_d)*vsize*nvec;

        return;
}

static void convertFwd(P7_OPROFILE *p7_op, oprofile_t *p) {

        if (!p7_op || !p) {
                fprintf(stderr, "%s:%d: error, either p7_op or p is NULL!\n", __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        const int M = p7_op->M;
        //const int K = p7_op->K;
        const int Kp = p7_op->abc->Kp;
        //const float *rsc = p7_op->abc->rsc;

        // Viterbi filter data

        const int vsize = p->fwdVSize;
        const int nvec  = p->fwdNVec;

        float *rfv_h    = p->rfv_d;

        float *tfv_BM_h = p->tfv_BM_d;
        float *tfv_MM_h = p->tfv_MM_d;
        float *tfv_IM_h = p->tfv_IM_d;
        float *tfv_DM_h = p->tfv_DM_d;
        float *tfv_MD_h = p->tfv_MD_d;
        float *tfv_MI_h = p->tfv_MI_d;
        float *tfv_II_h = p->tfv_II_d;
        float *tfv_DD_h = p->tfv_DD_d;

        // now fill the separated transitions buffers
        float *__srcPtr = (float *)p7_op->tfv;

        for(int i = 0; i < nvec; i++) {
                for(int j = 0; j < vsize; j++) {
                                
                        const int linOff = STRD_2_LINR(i*vsize + j, nvec, vsize);
                        if (linOff < M) {
                                const int srcVec =  linOff % p7_op->allocQ4;
                                const int srcLoc =  linOff / p7_op->allocQ4;

                                tfv_BM_h[i*vsize + j] = __srcPtr[srcVec*4*7 +  0 + srcLoc];
                                tfv_MM_h[i*vsize + j] = __srcPtr[srcVec*4*7 +  4 + srcLoc];
                                tfv_IM_h[i*vsize + j] = __srcPtr[srcVec*4*7 +  8 + srcLoc];
                                tfv_DM_h[i*vsize + j] = __srcPtr[srcVec*4*7 + 12 + srcLoc];
                                tfv_MD_h[i*vsize + j] = __srcPtr[srcVec*4*7 + 16 + srcLoc];
                                tfv_MI_h[i*vsize + j] = __srcPtr[srcVec*4*7 + 20 + srcLoc];
                                tfv_II_h[i*vsize + j] = __srcPtr[srcVec*4*7 + 24 + srcLoc];
                                tfv_DD_h[i*vsize + j] = __srcPtr[p7_op->allocQ4*4*7 + srcVec*4 + srcLoc];

                        } else {
                                tfv_BM_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                                tfv_MM_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                                tfv_IM_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                                tfv_DM_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                                tfv_MD_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                                tfv_MI_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                                tfv_II_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                                tfv_DD_h[i*vsize + j] = 0.0f;// expf(-INFINITY)
                        }

                }
        }

        for(int i = 0; i < Kp; i++) {

                const float *__srcPtr = (float *)p7_op->rfv[i];
                      float *__dstPtr = rfv_h + i*(vsize*nvec);

                for(int j = 0; j < nvec; j++) {
                        for(int k = 0; k < vsize; k++) {

                                const int dstOff = j*vsize + k;
                                const int linOff = STRD_2_LINR(dstOff, nvec, vsize);

                                if (linOff < p7_op->M) {
                                        const int srcOff = LINR_2_STRD(linOff, p7_op->allocQ4, 4);

                                        __dstPtr[dstOff] = __srcPtr[srcOff];
                                } else {
                                        __dstPtr[dstOff] = 0.0f;// expf(-INFINITY)
                                }
                        }
                }
        }

        p->fwdTAU    = p7_op->evparam[p7_FTAU];
        p->fwdLAMBDA = p7_op->evparam[p7_FLAMBDA];
#if 0
        printf("tfv separated:\n");
        for(int i = 0; i < nvec; i++) {

                printf("tfv[%2d]:\n", i);
                for(int j = 0; j < P7O_NTRANS-1; j++) {
                        float *src = NULL;
                        switch (j) {
                                case P7O_BM: src = tfv_BM_h; break;
                                case P7O_MM: src = tfv_MM_h; break;
                                case P7O_IM: src = tfv_IM_h; break;
                                case P7O_DM: src = tfv_DM_h; break;
                                case P7O_MD: src = tfv_MD_h; break;
                                case P7O_MI: src = tfv_MI_h; break;
                                case P7O_II: src = tfv_II_h; break;
                                //case P7O_DD: src = tfv_DD_h; break;
                        }
                        for(int k = 0; k < vsize; k++) {
                                printf(" %12f", src[i*vsize + k]);
                        }
                        printf("\n");
                }
                printf("\n");
        }
        printf("tfv[DD]:\n");
        for(int i = 0; i < nvec; i++) {
                for(int j = 0; j < vsize; j++) {
                        printf(" %12f", tfv_DD_h[i*vsize + j]);
                }
                printf("\n");
        }



        printf("rfv:\n");
        for(int i = 0; i < Kp; i++) {
                printf("rfv[%2d]:", i);
                for(int j = 0; j < M; j++) {
                        printf(" %12f", rfv_h[i*vsize*nvec + (j%nvec)*vsize + (j/nvec)]);
                }
                printf("\n");
        }

        printf("rfv strided:\n");
        for(int i = 0; i < Kp; i++) {
                printf("rfv[%2d]:", i);
                for(int j = 0; j < nvec; j++) {
                        for(int k = 0; k < vsize; k++) {
                                printf(" %12f", rfv_h[i*vsize*nvec + j*vsize + k]);
                        }
                }
                printf("\n");
        }
#endif
        return;
}

#if 0
oprofile_t *optProfileGet_from_p7Opt(int ndevice, int *devices, P7_OPROFILE *p7_op) {

        if (ndevice < 1 || !devices || !p7_op) {
                fprintf(stderr,
                        "%s:%d: error, one or more parameters has invalid values, ndevice: %d, devices: %p, p7_op: %p\n",
                        __FILE__, __LINE__, ndevice, devices, p7_op);
                exit(EXIT_FAILURE);
        }

        if (p7_op->M > MAX_MODEL_SIZE) {
                fprintf(stderr,
                        "%s:%d: error, passed model with size %d > than max (%d), increase value of MAX_MODEL_SIZE macro.\n",
                        __FILE__, __LINE__, p7_op->M, MAX_MODEL_SIZE);
                exit(EXIT_FAILURE);
        }

        oprofile_t *op = (oprofile_t *)Malloc(sizeof(*op));
        memset(op, 0, sizeof(*op));

        if (!vsizeTablesInited) {
#ifdef _OPENMP
                #pragma omp single
#endif
                {
                        // assumes all GPU are the same
                        cudaSetDevice(devices[0]);

                        compTableSSV();
                        compTableMSV();
                        compTableVit();
                        compTableFwd();
                }
                // vsizeTablesInited must be set after all the
                // threads have entered the if otherwise
                // if one th sets it before another one evaluate
                // the if cond the implied barrier at the end of
                // the pragma single will stall
#ifdef _OPENMP
                #pragma omp single
#endif
                {
                        vsizeTablesInited = 1;
                }
        }

        op->M  = p7_op->M;
        op->K  = p7_op->abc->K;
        op->Kp = p7_op->abc->Kp;
        
        // precompute vsize/nvec and buffers sizes
        getsizeSSV(p7_op, op);
        getsizeMSV(p7_op, op);
        getsizeBias(p7_op, op);
        getsizeVit(p7_op, op);
        getsizeFwd(p7_op, op);

        // do a single allocation for all the buffers
        op->totalMem_sz = __NMULT_256(op->rbv_sz) + // SSV / MSV
                          __NMULT_256(op->sbv_sz) +
                          
                          __NMULT_256(op->bg_fhmm_e_sz)  + // Bias 
                          __NMULT_256(op->bg_fhmm_eo_sz) + 
                          __NMULT_256(op->bg_fhmm_pi_sz) +
                          
                          __NMULT_256(op->rwv_sz) + __NMULT_256(op->twv_sz*8) + // Vit
                          __NMULT_256(op->rfv_sz) + __NMULT_256(op->tfv_sz*8);  // Forw / Bckw

        //printf("total memory required: %zu\n", op->totalMem_sz);

        CHECK_CUDA(cudaMallocManaged(&op->totalMem_d, op->totalMem_sz));

        op->rbv_d = (unsigned char *)op->totalMem_d; //op->rbv_sz;
        op->sbv_d = (unsigned char *)__OFFSET_ADDR(op->rbv_d, __NMULT_256(op->rbv_sz));

        op->bg_fhmm_e_d =  (float *)__OFFSET_ADDR(op->sbv_d,        __NMULT_256(op->sbv_sz));  // op->bg_fhmm_e_sz;
        op->bg_fhmm_eo_d = (float *)__OFFSET_ADDR(op->bg_fhmm_e_d,  __NMULT_256(op->bg_fhmm_e_sz)); // op->bg_fhmm_eo_sz;
        op->bg_fhmm_pi_d = (float *)__OFFSET_ADDR(op->bg_fhmm_eo_d, __NMULT_256(op->bg_fhmm_eo_sz)); // op->bg_fhmm_pi_sz;

        op->rwv_d = (short *)__OFFSET_ADDR(op->bg_fhmm_pi_d, __NMULT_256(op->bg_fhmm_pi_sz)); //op->rwv_sz;

        op->twv_BM_d = (short *)__OFFSET_ADDR(op->rwv_d , __NMULT_256(op->rwv_sz)); //op->twv_sz;
        op->twv_MM_d = (short *)__OFFSET_ADDR(op->twv_BM_d, op->twv_sz); //op->twv_sz;
        op->twv_IM_d = (short *)__OFFSET_ADDR(op->twv_MM_d, op->twv_sz); //op->twv_sz;
        op->twv_DM_d = (short *)__OFFSET_ADDR(op->twv_IM_d, op->twv_sz); //op->twv_sz;
        op->twv_MD_d = (short *)__OFFSET_ADDR(op->twv_DM_d, op->twv_sz); //op->twv_sz;
        op->twv_MI_d = (short *)__OFFSET_ADDR(op->twv_MD_d, op->twv_sz); //op->twv_sz;
        op->twv_II_d = (short *)__OFFSET_ADDR(op->twv_MI_d, op->twv_sz); //op->twv_sz;
        op->twv_DD_d = (short *)__OFFSET_ADDR(op->twv_II_d, op->twv_sz); //op->twv_sz;

        op->rfv_d = (float *)__OFFSET_ADDR(op->twv_BM_d , __NMULT_256(op->twv_sz*8)); //op->rfv_sz;

        op->tfv_BM_d = (float *)__OFFSET_ADDR(op->rfv_d, __NMULT_256(op->rfv_sz)); //op->tfv_sz;
        op->tfv_MM_d = (float *)__OFFSET_ADDR(op->tfv_BM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_IM_d = (float *)__OFFSET_ADDR(op->tfv_MM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_DM_d = (float *)__OFFSET_ADDR(op->tfv_IM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_MD_d = (float *)__OFFSET_ADDR(op->tfv_DM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_MI_d = (float *)__OFFSET_ADDR(op->tfv_MD_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_II_d = (float *)__OFFSET_ADDR(op->tfv_MI_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_DD_d = (float *)__OFFSET_ADDR(op->tfv_II_d, op->tfv_sz); //op->tfv_sz;

        // optimize structures
        convertSSV(p7_op, op);
        convertMSV(p7_op, op);
        convertBias(p7_op, op);
        convertVit(p7_op, op);
        convertFwd(p7_op, op);

        // Backward filter uses the Forward filter data structures
        //op->bckVSize = op->fwdVSize;
        //op->bckNVec = op->fwdNVec;


        // create temporary streams to overlap 
        // async prefetches with anything else
        // running ion the GPUs
        cudaStream_t *streams = (cudaStream_t *)Malloc(sizeof(*streams)*ndevice);
        for(int d = 0; d < ndevice; d++) {
                CHECK_CUDA(cudaSetDevice(devices[d]));
                CHECK_CUDA(cudaStreamCreate(streams+d));
        }

        CHECK_CUDA(cudaMemAdvise(op->totalMem_d, op->totalMem_sz, cudaMemAdviseSetReadMostly, 0));
        for(int d = 0; d < ndevice; d++) {
                CHECK_CUDA(cudaSetDevice(devices[d]));
                CHECK_CUDA(cudaMemPrefetchAsync(op->totalMem_d, op->totalMem_sz, devices[d], streams[d]));
        }

        for(int d = 0; d < ndevice; d++) {
                CHECK_CUDA(cudaSetDevice(devices[d]));
                CHECK_CUDA(cudaStreamSynchronize(streams[d]));
        }

        for(int d = 0; d < ndevice; d++) {
                CHECK_CUDA(cudaStreamDestroy(streams[d]));
        }
        free(streams);

        return op;
}
#endif

void optProfileDestroy(oprofile_t *op) {

        if (!op) {
                return;
        }

        if (op->totalMem_d) { CHECK_CUDA(cudaFree(op->totalMem_d)); }
        free(op);

        return;
}

void optProfileInit(int device) {

        if (!vsizeTablesInited) {
                // assumes all GPU are the same
                cudaSetDevice(device);

                compTableSSV();
                compTableMSV();
                compTableVit();
                compTableFwd();

                // vsizeTablesInited must be set after all the
                // threads have entered the if otherwise
                // if one th sets it before another one evaluate
                // the if cond the implied barrier at the end of
                // the pragma single will stall
                vsizeTablesInited = 1;
#if 0
                for(int i = 1; i <= MAX_MODEL_SIZE; i++) {
                        printf("%4d: SSV(%4d/%4d)   MSV(%4d/%4d)   Vit(%4d/%4d)   FwdBck(%4d/%4d)\n",
                                i,
                                vsizeTableSSV[i], MAX(2,DIV_UP(i, vsizeTableSSV[i])),
                                vsizeTableMSV[i], MAX(2,DIV_UP(i, vsizeTableMSV[i])),
                                vsizeTableVit[i], MAX(2,DIV_UP(i, vsizeTableVit[i])),
                                vsizeTableFwd[i], MAX(2,DIV_UP(i, vsizeTableFwd[i])));
                }
                exit(1);
#endif
        }
        return;
}

void optProfile_from_p7Opt_getSize(P7_OPROFILE *p7_op, oprofile_t *op) {

        if (!p7_op || !op) {
                fprintf(stderr,
                        "%s:%d: error, one or more parameters has invalid values, p7_op: %p, op: %p\n",
                        __FILE__, __LINE__, p7_op, op);
                exit(EXIT_FAILURE);
        }

        if (p7_op->M > MAX_MODEL_SIZE) {
                fprintf(stderr,
                        "%s:%d: error, passed model with size %d > than max (%d), increase value of MAX_MODEL_SIZE macro.\n",
                        __FILE__, __LINE__, p7_op->M, MAX_MODEL_SIZE);
                exit(EXIT_FAILURE);
        }

        op->M  = p7_op->M;
        op->K  = p7_op->abc->K;
        op->Kp = p7_op->abc->Kp;
        
        // precompute vsize/nvec and buffers sizes
        getsizeSSV(p7_op, op);
        getsizeMSV(p7_op, op);
        getsizeBias(p7_op, op);
        getsizeVit(p7_op, op);
        getsizeFwd(p7_op, op);

        // do a single allocation for all the buffers
        //op->totalMem_sz = __NMULT_256(op->rbv_sz) + // SSV / MSV
        size_t totalMem_sz = __NMULT_256(op->rbv_sz) + // SSV / MSV
                             __NMULT_256(op->sbv_sz) +

                             __NMULT_256(op->bg_fhmm_e_sz)  + // Bias 
                             __NMULT_256(op->bg_fhmm_eo_sz) + 
                             __NMULT_256(op->bg_fhmm_pi_sz) +

                             __NMULT_256(op->rwv_sz) + __NMULT_256(op->twv_sz*8) + // Vit
                             __NMULT_256(op->rfv_sz) + __NMULT_256(op->tfv_sz*8);  // Forw / Bckw

        op->totalMem_sz = totalMem_sz;

        return;
}

void optProfile_from_p7Opt_convert_extmem(P7_OPROFILE *p7_op, oprofile_t *op, unsigned char *mem) {

        if (!p7_op || !op) {
                fprintf(stderr,
                        "%s:%d: error, one or more parameters has invalid values, p7_op: %p, op: %p\n",
                        __FILE__, __LINE__, p7_op, op);
                exit(EXIT_FAILURE);
        }

        if (p7_op->M > MAX_MODEL_SIZE) {
                fprintf(stderr,
                        "%s:%d: error, passed model with size %d > than max (%d), increase value of MAX_MODEL_SIZE macro.\n",
                        __FILE__, __LINE__, p7_op->M, MAX_MODEL_SIZE);
                exit(EXIT_FAILURE);
        }

        op->totalMem_d = mem;

        op->rbv_d = (unsigned char *)op->totalMem_d; //op->rbv_sz;
        op->sbv_d = (unsigned char *)__OFFSET_ADDR(op->rbv_d, __NMULT_256(op->rbv_sz));

        op->bg_fhmm_e_d =  (float *)__OFFSET_ADDR(op->sbv_d,        __NMULT_256(op->sbv_sz));  // op->bg_fhmm_e_sz;
        op->bg_fhmm_eo_d = (float *)__OFFSET_ADDR(op->bg_fhmm_e_d,  __NMULT_256(op->bg_fhmm_e_sz)); // op->bg_fhmm_eo_sz;
        op->bg_fhmm_pi_d = (float *)__OFFSET_ADDR(op->bg_fhmm_eo_d, __NMULT_256(op->bg_fhmm_eo_sz)); // op->bg_fhmm_pi_sz;

        op->rwv_d = (short *)__OFFSET_ADDR(op->bg_fhmm_pi_d, __NMULT_256(op->bg_fhmm_pi_sz)); //op->rwv_sz;

        op->twv_BM_d = (short *)__OFFSET_ADDR(op->rwv_d , __NMULT_256(op->rwv_sz)); //op->twv_sz;
        op->twv_MM_d = (short *)__OFFSET_ADDR(op->twv_BM_d, op->twv_sz); //op->twv_sz;
        op->twv_IM_d = (short *)__OFFSET_ADDR(op->twv_MM_d, op->twv_sz); //op->twv_sz;
        op->twv_DM_d = (short *)__OFFSET_ADDR(op->twv_IM_d, op->twv_sz); //op->twv_sz;
        op->twv_MD_d = (short *)__OFFSET_ADDR(op->twv_DM_d, op->twv_sz); //op->twv_sz;
        op->twv_MI_d = (short *)__OFFSET_ADDR(op->twv_MD_d, op->twv_sz); //op->twv_sz;
        op->twv_II_d = (short *)__OFFSET_ADDR(op->twv_MI_d, op->twv_sz); //op->twv_sz;
        op->twv_DD_d = (short *)__OFFSET_ADDR(op->twv_II_d, op->twv_sz); //op->twv_sz;

        op->rfv_d = (float *)__OFFSET_ADDR(op->twv_BM_d , __NMULT_256(op->twv_sz*8)); //op->rfv_sz;

        op->tfv_BM_d = (float *)__OFFSET_ADDR(op->rfv_d, __NMULT_256(op->rfv_sz)); //op->tfv_sz;
        op->tfv_MM_d = (float *)__OFFSET_ADDR(op->tfv_BM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_IM_d = (float *)__OFFSET_ADDR(op->tfv_MM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_DM_d = (float *)__OFFSET_ADDR(op->tfv_IM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_MD_d = (float *)__OFFSET_ADDR(op->tfv_DM_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_MI_d = (float *)__OFFSET_ADDR(op->tfv_MD_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_II_d = (float *)__OFFSET_ADDR(op->tfv_MI_d, op->tfv_sz); //op->tfv_sz;
        op->tfv_DD_d = (float *)__OFFSET_ADDR(op->tfv_II_d, op->tfv_sz); //op->tfv_sz;

        // optimize structures
        convertSSV(p7_op, op);
        convertMSV(p7_op, op);
        convertBias(p7_op, op);
        convertVit(p7_op, op);
        convertFwd(p7_op, op);
        // nothing to convert for Bck,
        // it uses the same data as Fwd

        // Backward filter uses the Forward filter data structures
        //op->bckVSize = op->fwdVSize;
        //op->bckNVec = op->fwdNVec;

        return;
}

void optProfileGetHost_from_p7Opt(P7_OPROFILE *p7_op, oprofile_t *op) {

        // compute the sizes of the GPU filters' data structures
        optProfile_from_p7Opt_getSize(p7_op, op);

        if (op->totalMem_sz > op->totalMem_alloc) {

                //CHECK_CUDA(cudaMallocManaged(&op->totalMem_d, op->totalMem_sz));
                CHECK_CUDA(cudaFreeHost(op->totalMem_d));

                op->totalMem_alloc = op->totalMem_sz*2;
                CHECK_CUDA(cudaMallocHost((void **)&op->totalMem_d, op->totalMem_alloc));
        }

        // convert the hmmer data structures to GPU layout
        optProfile_from_p7Opt_convert_extmem(p7_op, op, op->totalMem_d);

        return;
}

void optProfileDev_SetEmpty(int device, size_t init_size, oprofile_t *op) {

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(device));

        if (op->totalMem_alloc == 0) {
                op->totalMem_alloc = init_size;
                CHECK_CUDA(cudaMalloc((void **)&op->totalMem_d, op->totalMem_alloc));
        }

        CHECK_CUDA(cudaSetDevice(prevDev));

        return;
}

void optProfileHostToDev(int device, oprofile_t *op_h, oprofile_t *op_d, cudaStream_t stream) {

        if (device < 0 || !op_h || !op_d) {
                fprintf(stderr,
                        "%s:%d: error, one or more parameters has invalid values, device: %d, p7_h: %p, op_d: %p\n",
                        __FILE__, __LINE__, device, op_h, op_d);
                exit(EXIT_FAILURE);
        }

        if (!vsizeTablesInited) {
                fprintf(stderr,
                        "%s:%d: error, this function can't be the first call to this module!\n",
                        __FILE__, __LINE__);
                exit(EXIT_FAILURE);
        }

        int prevDev;
        CHECK_CUDA(cudaGetDevice(&prevDev));
        CHECK_CUDA(cudaSetDevice(device));


        if (op_h->totalMem_sz > op_d->totalMem_alloc) {
                CHECK_CUDA(cudaFree(op_d->totalMem_d));

                op_d->totalMem_alloc = op_h->totalMem_sz;
                CHECK_CUDA(cudaMalloc((void **)&op_d->totalMem_d, op_d->totalMem_alloc));
        }
        op_d->totalMem_sz = op_h->totalMem_sz;

        // copy arrays data
        CHECK_CUDA(cudaMemcpyAsync(op_d->totalMem_d,
                                   op_h->totalMem_d,
                                   op_d->totalMem_sz,
                                   cudaMemcpyHostToDevice,
                                   stream));

        // copy scalars
        op_d->M = op_h->M;
        op_d->K = op_h->K;
        op_d->Kp = op_h->Kp;

        op_d->scale_b = op_h->scale_b;
        op_d->bias_b = op_h->bias_b;
        op_d->base_b = op_h->base_b;

        op_d->tbm_b = op_h->tbm_b;
        op_d->tec_b = op_h->tec_b;

        op_d->ssvNVec = op_h->ssvNVec;
        op_d->ssvVSize = op_h->ssvVSize;
        
        op_d->msvNVec = op_h->msvNVec;
        op_d->msvVSize = op_h->msvVSize;

        op_d->sbv_sz = op_h->sbv_sz;
        op_d->rbv_sz = op_h->rbv_sz;

        op_d->msvMU = op_h->msvMU;
        op_d->msvLAMBDA = op_h->msvLAMBDA;

        op_d->bg_fhmm_e_sz = op_h->bg_fhmm_e_sz;
        op_d->bg_fhmm_eo_sz = op_h->bg_fhmm_eo_sz;
        op_d->bg_fhmm_pi_sz = op_h->bg_fhmm_pi_sz;

        op_d->biasMU = op_h->biasMU;
        op_d->biasLAMBDA = op_h->biasLAMBDA;

        op_d->scale_w = op_h->scale_w;
        op_d->base_w = op_h->base_w;
        op_d->ddbound_w = op_h->ddbound_w;

        op_d->vitNVec = op_h->vitNVec;
        op_d->vitVSize = op_h->vitVSize;

        op_d->rwv_sz = op_h->rwv_sz;
        op_d->twv_sz = op_h->twv_sz;

        op_d->vitMU = op_h->vitMU;
        op_d->vitLAMBDA = op_h->vitLAMBDA;

        op_d->fwdNVec = op_h->fwdNVec;
        op_d->fwdVSize = op_h->fwdVSize;

        op_d->rfv_sz = op_h->rfv_sz;
        op_d->tfv_sz = op_h->tfv_sz;

        op_d->fwdTAU = op_h->fwdTAU;
        op_d->fwdLAMBDA = op_h->fwdLAMBDA;

        //op_d->bckNVec = op_h->bckNVec;
        //op_d->bckVSize = op_h->bckVSize;


        op_d->rbv_d = (unsigned char *)op_d->totalMem_d; //op->rbv_sz;

        op_d->sbv_d = (unsigned char *)__OFFSET_ADDR(op_d->rbv_d, __NMULT_256(op_d->rbv_sz));

        op_d->bg_fhmm_e_d =  (float *)__OFFSET_ADDR(op_d->sbv_d,        __NMULT_256(op_d->sbv_sz));  // op_d->bg_fhmm_e_sz;
        op_d->bg_fhmm_eo_d = (float *)__OFFSET_ADDR(op_d->bg_fhmm_e_d,  __NMULT_256(op_d->bg_fhmm_e_sz)); // op_d->bg_fhmm_eo_sz;
        op_d->bg_fhmm_pi_d = (float *)__OFFSET_ADDR(op_d->bg_fhmm_eo_d, __NMULT_256(op_d->bg_fhmm_eo_sz)); // op_d->bg_fhmm_pi_sz;

        op_d->rwv_d = (short *)__OFFSET_ADDR(op_d->bg_fhmm_pi_d, __NMULT_256(op_d->bg_fhmm_pi_sz)); //op_d->rwv_sz;

        op_d->twv_BM_d = (short *)__OFFSET_ADDR(op_d->rwv_d , __NMULT_256(op_d->rwv_sz)); //op_d->twv_sz;
        op_d->twv_MM_d = (short *)__OFFSET_ADDR(op_d->twv_BM_d, op_d->twv_sz); //op_d->twv_sz;
        op_d->twv_IM_d = (short *)__OFFSET_ADDR(op_d->twv_MM_d, op_d->twv_sz); //op_d->twv_sz;
        op_d->twv_DM_d = (short *)__OFFSET_ADDR(op_d->twv_IM_d, op_d->twv_sz); //op_d->twv_sz;
        op_d->twv_MD_d = (short *)__OFFSET_ADDR(op_d->twv_DM_d, op_d->twv_sz); //op_d->twv_sz;
        op_d->twv_MI_d = (short *)__OFFSET_ADDR(op_d->twv_MD_d, op_d->twv_sz); //op_d->twv_sz;
        op_d->twv_II_d = (short *)__OFFSET_ADDR(op_d->twv_MI_d, op_d->twv_sz); //op_d->twv_sz;
        op_d->twv_DD_d = (short *)__OFFSET_ADDR(op_d->twv_II_d, op_d->twv_sz); //op_d->twv_sz;

        op_d->rfv_d = (float *)__OFFSET_ADDR(op_d->twv_BM_d , __NMULT_256(op_d->twv_sz*8)); //op_d->rfv_sz;

        op_d->tfv_BM_d = (float *)__OFFSET_ADDR(op_d->rfv_d, __NMULT_256(op_d->rfv_sz)); //op_d->tfv_sz;
        op_d->tfv_MM_d = (float *)__OFFSET_ADDR(op_d->tfv_BM_d, op_d->tfv_sz); //op_d->tfv_sz;
        op_d->tfv_IM_d = (float *)__OFFSET_ADDR(op_d->tfv_MM_d, op_d->tfv_sz); //op_d->tfv_sz;
        op_d->tfv_DM_d = (float *)__OFFSET_ADDR(op_d->tfv_IM_d, op_d->tfv_sz); //op_d->tfv_sz;
        op_d->tfv_MD_d = (float *)__OFFSET_ADDR(op_d->tfv_DM_d, op_d->tfv_sz); //op_d->tfv_sz;
        op_d->tfv_MI_d = (float *)__OFFSET_ADDR(op_d->tfv_MD_d, op_d->tfv_sz); //op_d->tfv_sz;
        op_d->tfv_II_d = (float *)__OFFSET_ADDR(op_d->tfv_MI_d, op_d->tfv_sz); //op_d->tfv_sz;
        op_d->tfv_DD_d = (float *)__OFFSET_ADDR(op_d->tfv_II_d, op_d->tfv_sz); //op_d->tfv_sz;
        
        CHECK_CUDA(cudaSetDevice(prevDev));

        return;
}

void optProfileDestroyHost(oprofile_t *op) {

        if (!op) {
                return;
        }
        if (op->totalMem_alloc && op->totalMem_d) {
                CHECK_CUDA(cudaFreeHost(op->totalMem_d));
        }

        op->totalMem_d     = NULL;                                            
        op->totalMem_alloc = 0;                                               
        op->totalMem_sz    = 0;

        return;
}

void optProfileDestroyDev(oprofile_t *op) {

        if (!op) {
                return;
        }
        if (op->totalMem_alloc && op->totalMem_d) {
                CHECK_CUDA(cudaFree(op->totalMem_d));
        }

        op->totalMem_d     = NULL;                                            
        op->totalMem_alloc = 0;                                               
        op->totalMem_sz    = 0;

        return;
}
