/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __CUFILTER_H__
#define __CUFILTER_H__

// This is a GPU-specific context 
// for the filtering process; it
// contains the data structures allocated
// on a GPU to run the filtering kernels;
// all arrays are allocated with 
// cudaMalloc() on "device"
typedef struct {

        int device;
        long long maxSeqNum;

        // these buffers are used to hold the input/output
        // sequence indices for each subsequent filter
        // in the pipeline SSV/MSV, Bias, Viterbi, Forward, Backward
/*
        long long *seqNum0_d;
        long long *seqInd0_d;
        
        long long *seqNum1_d;
        long long *seqInd1_d;
*/
        // BEGIN of SSV/MSV filter data
        // SSV is actually part of MSV
        // and only those sequences that
        // for which SSV fails to compute
        // a score are passed to MSV
        unsigned int *ssvSeqMaxE_d;
        long long    *ssvFailNum_h;
        long long    *ssvFailNum_d;
        long long    *ssvFailInd_d;

        long long    *msvPassNum_h;
        long long    *msvPassNum_d;
        long long    *msvPassInd_d;
        float        *msvScore_d;   
        // END of SSV/MSV filter data

        // BEGIN of Bias filter data
        long long *biasPassNum_h;
        long long *biasPassNum_d;
        long long *biasPassInd_d;
        float     *biasScore_d;   
        // END of Bias filter data

        // BEGIN of Viterbi filter data
        long long *vitPassNum_h;
        long long *vitPassNum_d;
        long long *vitPassInd_d;
        float     *vitScore_d;   
        // END of Viterbi filter data

        // BEGIN of Forward filter data
        long long *fwdPassNum_h;
        long long *fwdPassNum_d;
        long long *fwdPassInd_d;
        float     *fwdPassScr_d; // forward scores are needed in the
                                 // cu_hpc_hmmsearch code so we put in
                                 // this array the values coherently
                                 // with fwdPassInd_d[] 
        float     *fwdScore_d;   

        long long *fwdPassSrc_d; // used to compact the XMX buffers
                                // computed by cuFwdFilter() for the
                                // seqs that passed Viterbi, into 
                                // those that passed Forward (that will
                                // be in correspondence with the XMXs
                                // computed by Backward)
        long long *fwdXmxOff_d;
        long long  xmxBufLen;
        float     *fwdXmxBuf_d; // After cuFwdFilter():
                                //   i-th seq that passed Fwd, with index
                                //   fwdPassInd_d[i], has xmx buffer at
                                //   fwdXmxBuf_d[fwdXmxOff_d[i]]
        // END of Forward filter data

        // BEGIN of Backward filter data
        // backward "filter" in not a real filter
        // it just computes the backward xmx array
        // for the sequnces that pass Forward;
        // for now we'll keep these buffers in case
        // they will be necessary in the future
        long long *bckPassNum_h;
        long long *bckPassNum_d; // = seqNum0_d;
        long long *bckPassInd_d; // = seqInd0_d;
        float     *bckScore_d; //

        long long     *bckXmxOff_d;
        float         *bckXmxBuf_d; // allocated as sizeof(*bckXmxBuf_d)*P7X_NXCELLS*xmxBufLen
        unsigned char *bckHasOwnScale_d;
        // END of Backward filter data

        // this array holds the probabilities P
        // computed in p7_pipeline.c after
        // each filter (msv, bias, viterbi);
        // it is set by msv and bias in order
        // for the vit filter to decide which
        // sequences to process among those
        // that passed MSV and, if executed,
        // Bias
        double *P_d;

} cuFilterCtx_t;

#ifdef __cplusplus
extern "C" {
#endif

cuFilterCtx_t *cuFilterCreateCtx(int device, long long maxSeqNum);
void cuFilterDestroyCtx(cuFilterCtx_t *ctx);

#ifdef __cplusplus
}
#endif


#endif
