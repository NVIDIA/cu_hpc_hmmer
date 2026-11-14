/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * cu_hpc_hmmsearch: search profile HMM(s) against a sequence database.
 *
 * OpenMP/CUDA version by Mauro Bisson (maurob@nvidia.com). The OpenMP
 * parallelization strategy follows the one of hpc_hmmsearch by William
 * Arndt (https://github.com/Larofeticus/hpc_hmmsearch).
 */

#include <p7_config.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

#include <malloc.h>

#include "easel.h"
#include "esl_alphabet.h"
#include "esl_getopts.h"
#include "esl_msa.h"
#include "esl_msafile.h"
#include "esl_sq.h"
#include "esl_sqio.h"

#include "hmmer.h"

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <nvml.h>

#include "cudamacro.h"
#include "oprofile.h"
#include "utils.h"
#include "hpc_globals.h"
#include "hpc_stream.h"
#include "cu_slot.h"
#include "cu_hpc_utils.h"

#define DYN_LOAD_BAL_MIN_BUF_SIZE (1)
#define INITIAL_SEQLEN_ALLOC_SIZE (360)
#define INITIAL_DEV_OPROFILE_SIZE ONE_MB

// stop with an error if a write to an output stream fails (negative return value)
#define CHECK_WRITE(call) do { if ((call) < 0) p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); } while (0)

// number of work units (sequence ranges) still to be processed; when it
// drops below the thread count, running units hand part of their
// remaining range to new tasks
int g_work_counter;

int g_do_proc_work;
int g_do_proc_cpu_work;

typedef struct {
        // command-line options
        ESL_GETOPTS *go;

        // alphabet of the models and of the sequences
        ESL_ALPHABET *abc;

        // output streams: main output, alignment of the hits (-A)
        // and the three tabular outputs
        FILE *ofp;
        FILE *afp;
        FILE *tblfp;
        FILE *domtblfp;
        FILE *pfamtblfp;

        // max width of the text output lines, 0 if unlimited
        int textw;

        // number of OpenMP threads
        int num_threads;

        // to make sure to print
        // TabularTargets/Domains
        // header only once
        int tbl_header_done;
        int domtbl_header_done;

        // total sequences in the target db, or 0 if not known up front
        // (non-indexable stream). Used to give every work unit the same search
        // space when deciding which hits to create.
        int nseq_db; 
} outputInfo_t;

// "Global" application configuration shared by all threads
//
// This structure is passed to routines within main.c, as a means of
// semi-encapsulation of shared data amongst different parallel processes
// (threads).
typedef struct {
        char            *dbfile;            /* target sequence database file                   */
        char            *hmmfile;           /* query HMM file                                  */

        int ndev;         /* number of GPUs in use */
        int *devs_pci_id; /* indices of the GPUs before CUDA_VISIBLE_DEVICES resitrction */
        int *devs;        /* indices of the GPUs after  CUDA_VISIBLE_DEVICES resitrction */
} config_t;

#define REPOPTS     "-E,-T,--cut_ga,--cut_nc,--cut_tc"
#define DOMREPOPTS  "--domE,--domT,--cut_ga,--cut_nc,--cut_tc"
#define INCOPTS     "--incE,--incT,--cut_ga,--cut_nc,--cut_tc"
#define INCDOMOPTS  "--incdomE,--incdomT,--cut_ga,--cut_nc,--cut_tc"
#define THRESHOPTS  "-E,-T,--domE,--domT,--incE,--incT,--incdomE,--incdomT,--cut_ga,--cut_nc,--cut_tc"

static ESL_OPTIONS options[] = {
        /* name           type         default  env  range     toggles   reqs   incomp              help                                                      docgroup*/
        { "-h",           eslARG_NONE,   FALSE, NULL, NULL,    NULL,  NULL,  NULL,            "show brief help on version and usage",                         1 },
        /* Control of output */
        { "-o",           eslARG_OUTFILE, NULL, NULL, NULL,    NULL,  NULL,  NULL,            "direct output to file <f>, not stdout",                        2 },
        { "-A",           eslARG_OUTFILE, NULL, NULL, NULL,    NULL,  NULL,  NULL,            "save multiple alignment of all hits to file <f>",              2 },
        { "--tblout",     eslARG_OUTFILE, NULL, NULL, NULL,    NULL,  NULL,  NULL,            "save parseable table of per-sequence hits to file <f>",        2 },
        { "--domtblout",  eslARG_OUTFILE, NULL, NULL, NULL,    NULL,  NULL,  NULL,            "save parseable table of per-domain hits to file <f>",          2 },
        { "--pfamtblout", eslARG_OUTFILE, NULL, NULL, NULL,    NULL,  NULL,  NULL,            "save table of hits and domains to file, in Pfam format <f>",   2 },
        { "--acc",        eslARG_NONE,   FALSE, NULL, NULL,    NULL,  NULL,  NULL,            "prefer accessions over names in output",                       2 },
        { "--noali",      eslARG_NONE,   FALSE, NULL, NULL,    NULL,  NULL,  NULL,            "don't output alignments, so output is smaller",                2 },
        { "--notextw",    eslARG_NONE,    NULL, NULL, NULL,    NULL,  NULL, "--textw",        "unlimit ASCII text output line width",                         2 },
        { "--textw",      eslARG_INT,    "120", NULL, "n>=120",NULL,  NULL, "--notextw",      "set max width of ASCII text output lines",                     2 },
        /* Control of reporting thresholds */
        { "-E",           eslARG_REAL,  "10.0", NULL, "x>0",   NULL,  NULL,  REPOPTS,         "report sequences <= this E-value threshold in output",         4 },
        { "-T",           eslARG_REAL,   FALSE, NULL, NULL,    NULL,  NULL,  REPOPTS,         "report sequences >= this score threshold in output",           4 },
        { "--domE",       eslARG_REAL,  "10.0", NULL, "x>0",   NULL,  NULL,  DOMREPOPTS,      "report domains <= this E-value threshold in output",           4 },
        { "--domT",       eslARG_REAL,   FALSE, NULL, NULL,    NULL,  NULL,  DOMREPOPTS,      "report domains >= this score cutoff in output",                4 },
        /* Control of inclusion (significance) thresholds */
        { "--incE",       eslARG_REAL,  "0.01", NULL, "x>0",   NULL,  NULL,  INCOPTS,         "consider sequences <= this E-value threshold as significant",  5 },
        { "--incT",       eslARG_REAL,   FALSE, NULL, NULL,    NULL,  NULL,  INCOPTS,         "consider sequences >= this score threshold as significant",    5 },
        { "--incdomE",    eslARG_REAL,  "0.01", NULL, "x>0",   NULL,  NULL,  INCDOMOPTS,      "consider domains <= this E-value threshold as significant",    5 },
        { "--incdomT",    eslARG_REAL,   FALSE, NULL, NULL,    NULL,  NULL,  INCDOMOPTS,      "consider domains >= this score threshold as significant",      5 },
        /* Model-specific thresholding for both reporting and inclusion */
        { "--cut_ga",     eslARG_NONE,   FALSE, NULL, NULL,    NULL,  NULL,  THRESHOPTS,      "use profile's GA gathering cutoffs to set all thresholding",   6 },
        { "--cut_nc",     eslARG_NONE,   FALSE, NULL, NULL,    NULL,  NULL,  THRESHOPTS,      "use profile's NC noise cutoffs to set all thresholding",       6 },
        { "--cut_tc",     eslARG_NONE,   FALSE, NULL, NULL,    NULL,  NULL,  THRESHOPTS,      "use profile's TC trusted cutoffs to set all thresholding",     6 },
        /* Control of acceleration pipeline */
        { "--max",        eslARG_NONE,   FALSE, NULL, NULL,    NULL,  NULL, "--F1,--F2,--F3", "Turn all heuristic filters off (less speed, more power)",      7 },
        { "--F1",         eslARG_REAL,  "0.02", NULL, NULL,    NULL,  NULL, "--max",          "Stage 1 (MSV) threshold: promote hits w/ P <= F1",             7 },
        { "--F2",         eslARG_REAL,  "1e-3", NULL, NULL,    NULL,  NULL, "--max",          "Stage 2 (Vit) threshold: promote hits w/ P <= F2",             7 },
        { "--F3",         eslARG_REAL,  "1e-5", NULL, NULL,    NULL,  NULL, "--max",          "Stage 3 (Fwd) threshold: promote hits w/ P <= F3",             7 },
        { "--nobias",     eslARG_NONE,   NULL,  NULL, NULL,    NULL,  NULL, "--max",          "turn off composition bias filter",                             7 },

        /* Other options */
        { "--nonull2",    eslARG_NONE,   NULL,  NULL, NULL,    NULL,  NULL,  NULL,            "turn off biased composition score corrections",               12 },
        { "-Z",           eslARG_REAL,   FALSE, NULL, "x>0",   NULL,  NULL,  NULL,            "set # of comparisons done, for E-value calculation",          12 },
        { "--domZ",       eslARG_REAL,   FALSE, NULL, "x>0",   NULL,  NULL,  NULL,            "set # of significant seqs, for domain E-value calculation",   12 },
        { "--seed",       eslARG_INT,    "42",  NULL, "n>=0",  NULL,  NULL,  NULL,            "set RNG seed to <n> (if 0: one-time arbitrary seed)",         12 },
        { "--tformat",    eslARG_STRING,  NULL, NULL, NULL,    NULL,  NULL,  NULL,            "assert target <seqfile> is in format <s>: no autodetection",  12 },

        // buffer sizes and thread count
        { "--seq_buffer", eslARG_INT, "200000", NULL, "n>=1", NULL, NULL, NULL,               "number of sequences per sequence buffer",                    13 },
        { "--hmm_buffer", eslARG_INT,     "500", NULL, "n>=1", NULL, NULL, NULL,               "number of models per model buffer",                          13 },
        { "--cpu",        eslARG_INT,      "1", "OMP_NUM_THREADS", "n>=1", NULL, NULL, NULL,  "number of OpenMP threads",                                    13 },

        /* GPU options */
        /*      name        type  default   env  range  toggles   reqs   incomp                                            help  docgroup */
        {             "--gpu", eslARG_INT,       "0", NULL,  NULL,    NULL,  NULL,    NULL,                                 "First GPU to use",       14 },
        {            "--ngpu", eslARG_INT,       "1", NULL,  NULL,    NULL,  NULL,    NULL,                 "Number of GPUs to use from first",       14 },
        {         "--nstream", eslARG_INT,       "6", NULL,  NULL,    NULL,  NULL,    NULL,                  "Number of stream per GPU to use",       14 },
        {         "--sortseq", eslARG_NONE,     NULL, NULL,  NULL,    NULL,  NULL,    NULL,                     "Toggle sequence buffers sort",       14 },
        {        "--gpu-list", eslARG_STRING,   NULL, NULL,  NULL,    NULL,  NULL,    NULL,                     "Explicit list of GPUs to use",       14 },
        {                "-v", eslARG_NONE,     NULL, NULL,  NULL,    NULL,  NULL,    NULL,                            "Toggle verbose output",       13 },
        {  "--dry-run-noproc", eslARG_NONE,     NULL, NULL,  NULL,    NULL,  NULL,    NULL, "read inputs and fill buffers only, no processing",       15 },
        {"--dry-run-gpu-only", eslARG_NONE,     NULL, NULL,  NULL,    NULL,  NULL,    NULL, "run GPU filters only, skip the CPU pipeline tail",       15 },

        {  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};

static char usage[]  = "[options] <hmmfile> <seqdb>";
static char banner[] = "search profile(s) against a sequence database (OpenMP/CUDA parallel version)";


/* ---- external (p7_pipeline_tail.c — no header) ---- */

/* p7_PipelineTail()   [external, defined in p7_pipeline_tail.c]
 * Finish the CPU portion of the pipeline for one sequence that passed the GPU
 * filters: starting from the GPU-computed Forward score <fwdsc>, complete domain
 * identification/scoring and append any reportable hits to <hitlist>. Declared
 * here because p7_pipeline_tail.c ships no header.
 */
extern int  p7_PipelineTail(P7_PIPELINE *pli, P7_OPROFILE *om, P7_BG *bg,
                            const ESL_SQ *sq, const ESL_SQ *ntsq,
                            P7_TOPHITS *hitlist, float fwdsc);

/* ---- CLI ---- */

/* process_commandline()
 * Parse argv into a fresh ESL_GETOPTS and return the HMM-file and sequence-DB
 * file names. Handles -h/usage and exits on a parse error.
 */
static int  process_commandline(int argc, char **argv, ESL_GETOPTS **ret_go,
                                char **ret_hmmfile, char **ret_seqfile);

/* output_header()
 * Print the run banner (version, options in effect, query/target files) to <ofp>.
 */
static int  output_header(FILE *ofp, const ESL_GETOPTS *go, char *hmmfile, char *seqfile);

/* ---- input buffers ---- */

/* get_hmm_buffer()
 * Read the next batch of up to <hmm_buffer_len> HMMs (readHmmStream) and convert
 * them into the GPU-side optimized-profile buffer <cuhmms>; <*nread> gets the count.
 * Returns eslOK while models remain, eslEOF at end of file.
 */
static int  get_hmm_buffer(hmmStream_t *stream, int hmm_buffer_len, int *nread,
                           hmmBuffer_t **hmms, cudaHmmData_t *cuhmms, outputInfo_t *outinfo);

/* get_seq_buffer()
 * Read the next batch of up to <seq_buffer_len> DB sequences (readSeqStream),
 * optionally sort them longest-first when <sortseq> is set, and pack them into the
 * pinned CUDA sequence buffer <cuseqs>; <*nread> gets the count. Returns eslOK while
 * sequences remain, eslEOF at end of file.
 */
static int  get_seq_buffer(int sortseq, seqStream_t *stream, int seq_buffer_len,
                           int *nread, ESL_SQ **seqs, cudaSeqData_t *cuseqs);

/* ---- compute ---- */

/* proc_buffers()
 * Dispatch one (<nseq> sequences) x (<nhmm> HMMs) tile: fan the HMMs out over the
 * NUMA-aware slot pool as OpenMP tasks, each running process_seqs() on a GPU slot.
 */
static void proc_buffers(int nseq, ESL_SQ **seqs, cudaSeqData_t *cuseqs,
                         int nhmm, hmmBuffer_t **hmms, cudaHmmData_t *cuhmms,
                         slotPool_t *pool, outputInfo_t *outinfo);

/* process_seqs()
 * GPU worker: run the filter pipeline (SSV/MSV/Bias/Viterbi/Forward/Backward) for
 * all <nseq> sequences in <cuseqs> against one HMM <hmm>/<cuOP_h> on the device held
 * by slot <sinfo>, then pass the survivors to finishSeqCpu().
 */
static int  process_seqs(slotInfo_t *sinfo, cudaSeqData_t *cuseqs, oprofile_t *cuOP_h,
                         hmmBuffer_t *hmm, int nseq, ESL_SQ **seqs, outputInfo_t *outinfo);

/* finishSeqCpu()
 * For the sequences that passed the GPU filters (compacted into <seqs_compact> with
 * their GPU scores/matrices), run the CPU pipeline tail (p7_PipelineTail) and merge
 * the resulting hits into <hmm>'s tophits.
 */
static int  finishSeqCpu(int nseq, ESL_SQ **seqs_compact, float *fwdPassScr,
                         unsigned char *bckHasOwnScale, long long *xmxOff,
                         float *fwdXmxBuf, float *bckXmxBuf,
                         hmmBuffer_t *hmm, outputInfo_t *outinfo);

/* ---- output ---- */

/* output_hmm()
 * Write one HMM's accumulated results to the human-readable (<ofp>), alignment
 * (<afp>) and tabular (<tblfp>/<domtblfp>/<pfamtblfp>) streams, printing each
 * table's header only when <tbl_header>/<domtbl_header> ask for it.
 */
static void output_hmm(hmmBuffer_t *hmm, FILE *ofp, FILE *afp, FILE *tblfp,
                       FILE *domtblfp, FILE *pfamtblfp,
                       int tbl_header, int domtbl_header, outputInfo_t *outinfo);

/* write_hmm_buffer()
 * Write a whole batch of <nhmm> HMMs' results in file order via output_hmm(),
 * arranging that each table header is emitted exactly once across the batch.
 */
static void write_hmm_buffer(int nhmm, hmmBuffer_t **hmms, outputInfo_t *outinfo);

/* ---- orchestrator ---- */

/* omp_master()
 * Top-level orchestrator (one OpenMP master thread): open the HMM and sequence
 * streams, build the slot pool and double buffers, drive the HMM-batch x
 * sequence-batch loop (get_hmm_buffer/get_seq_buffer -> proc_buffers) and the final
 * output. Called from main().
 */
static int  omp_master(ESL_GETOPTS *go, config_t *cfg);

/* ---- debug ---- */
static void print_esl_sq(ESL_SQ *s);
static void printOprofile(P7_OPROFILE *om);


static int process_commandline(int argc, char **argv, ESL_GETOPTS **ret_go, char **ret_hmmfile, char **ret_seqfile) {

  ESL_GETOPTS *go = esl_getopts_Create(options);
  int          status;

  if (esl_opt_ProcessEnvironment(go)         != eslOK)  { if (printf("Failed to process environment: %s\n", go->errbuf) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_ProcessCmdline(go, argc, argv) != eslOK)  { if (printf("Failed to parse command line: %s\n",  go->errbuf) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_VerifyConfig(go)               != eslOK)  { if (printf("Failed to parse command line: %s\n",  go->errbuf) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }

  /* help format: */
  if (esl_opt_GetBoolean(go, "-h") == TRUE)
  {
    p7_banner(stdout, argv[0], banner);
    esl_usage(stdout, argv[0], usage);
    if (puts("\nBasic options:")                                           < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 1, 2, 80); /* 1= group; 2 = indentation; 80=textwidth*/

    if (puts("\nOptions directing output:")                                < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 2, 2, 80);

    if (puts("\nOptions controlling reporting thresholds:")                < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 4, 2, 80);

    if (puts("\nOptions controlling inclusion (significance) thresholds:") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 5, 2, 80);

    if (puts("\nOptions controlling model-specific thresholding:")         < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 6, 2, 80);

    if (puts("\nOptions controlling acceleration heuristics:")             < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 7, 2, 80);

    if (puts("\nOther expert options:")                                    < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 12, 2, 80);

    if (puts("\nInput buffering and threading options:")                   < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 13, 2, 80);

    if (puts("\nGPU control:")                                             < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 14, 2, 80);

    if (puts("\nDebugging options (development use):")                     < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
    esl_opt_DisplayHelp(stdout, go, 15, 2, 80);
    exit(0);
  }

  if (esl_opt_ArgNumber(go)                  != 2)     { if (puts("Incorrect number of command line arguments.")      < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if ((*ret_hmmfile = esl_opt_GetArg(go, 1)) == NULL)  { if (puts("Failed to get <hmmfile> argument on command line") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if ((*ret_seqfile = esl_opt_GetArg(go, 2)) == NULL)  { if (puts("Failed to get <seqdb> argument on command line")   < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }

  /* Validate any attempted use of stdin streams */
  if (strcmp(*ret_hmmfile, "-") == 0 && strcmp(*ret_seqfile, "-") == 0) 
    { if (puts("Either <hmmfile> or <seqdb> may be '-' (to read from stdin), but not both.") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }

  *ret_go = go;
  return eslOK;

FAILURE:  /* all errors handled here are user errors, so be polite.  */
  esl_usage(stdout, argv[0], usage);
  if (puts("\nwhere most common options are:")                                 < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
  esl_opt_DisplayHelp(stdout, go, 1, 2, 80); /* 1= group; 2 = indentation; 80=textwidth*/
  if (printf("\nTo see more help on available options, do %s -h\n\n", argv[0]) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
  esl_getopts_Destroy(go);
  exit(1);

ERROR:
  if (go) esl_getopts_Destroy(go);
  exit(status);
}

static int output_header(FILE *ofp, const ESL_GETOPTS *go, char *hmmfile, char *seqfile) {

  p7_banner(ofp, go->argv[0], banner);

  if (fprintf(ofp, "# query HMM file:                  %s\n", hmmfile)                                                                                 < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (fprintf(ofp, "# target sequence database:        %s\n", seqfile)                                                                                 < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-o")           && fprintf(ofp, "# output directed to file:         %s\n",             esl_opt_GetString(go, "-o"))           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-A")           && fprintf(ofp, "# MSA of all hits saved to file:   %s\n",             esl_opt_GetString(go, "-A"))           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--tblout")     && fprintf(ofp, "# per-seq hits tabular output:     %s\n",             esl_opt_GetString(go, "--tblout"))     < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domtblout")  && fprintf(ofp, "# per-dom hits tabular output:     %s\n",             esl_opt_GetString(go, "--domtblout"))  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--pfamtblout") && fprintf(ofp, "# pfam-style tabular hit output:   %s\n",             esl_opt_GetString(go, "--pfamtblout")) < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--acc")        && fprintf(ofp, "# prefer accessions over names:    yes\n")                                                   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--noali")      && fprintf(ofp, "# show alignments in output:       no\n")                                                    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--notextw")    && fprintf(ofp, "# max ASCII text line length:      unlimited\n")                                             < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--textw")      && fprintf(ofp, "# max ASCII text line length:      %d\n",             esl_opt_GetInteger(go, "--textw"))     < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-E")           && fprintf(ofp, "# sequence reporting threshold:    E-value <= %g\n",  esl_opt_GetReal(go, "-E"))             < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-T")           && fprintf(ofp, "# sequence reporting threshold:    score >= %g\n",    esl_opt_GetReal(go, "-T"))             < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domE")       && fprintf(ofp, "# domain reporting threshold:      E-value <= %g\n",  esl_opt_GetReal(go, "--domE"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domT")       && fprintf(ofp, "# domain reporting threshold:      score >= %g\n",    esl_opt_GetReal(go, "--domT"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incE")       && fprintf(ofp, "# sequence inclusion threshold:    E-value <= %g\n",  esl_opt_GetReal(go, "--incE"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incT")       && fprintf(ofp, "# sequence inclusion threshold:    score >= %g\n",    esl_opt_GetReal(go, "--incT"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incdomE")    && fprintf(ofp, "# domain inclusion threshold:      E-value <= %g\n",  esl_opt_GetReal(go, "--incdomE"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incdomT")    && fprintf(ofp, "# domain inclusion threshold:      score >= %g\n",    esl_opt_GetReal(go, "--incdomT"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--cut_ga")     && fprintf(ofp, "# model-specific thresholding:     GA cutoffs\n")                                            < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--cut_nc")     && fprintf(ofp, "# model-specific thresholding:     NC cutoffs\n")                                            < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--cut_tc")     && fprintf(ofp, "# model-specific thresholding:     TC cutoffs\n")                                            < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--max")        && fprintf(ofp, "# Max sensitivity mode:            on [all heuristic filters off]\n")                        < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--F1")         && fprintf(ofp, "# MSV filter P threshold:       <= %g\n",             esl_opt_GetReal(go, "--F1"))           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--F2")         && fprintf(ofp, "# Vit filter P threshold:       <= %g\n",             esl_opt_GetReal(go, "--F2"))           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--F3")         && fprintf(ofp, "# Fwd filter P threshold:       <= %g\n",             esl_opt_GetReal(go, "--F3"))           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--nobias")     && fprintf(ofp, "# biased composition HMM filter:   off\n")                                                   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");

  if (esl_opt_IsUsed(go, "--seq_buffer") && fprintf(ofp, "# sequence buffer size (no. of sequences):    <= %d\n",    esl_opt_GetInteger(go, "--seq_buffer"))       < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--hmm_buffer")       && fprintf(ofp, "# model buffer size (no. of models):   <= %d\n",                esl_opt_GetInteger(go, "--hmm_buffer"))             < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--cpu")    && fprintf(ofp, "# number of OpenMP threads:                    %d\n",                     esl_opt_GetInteger(go, "--cpu"))             < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");

  if (esl_opt_IsUsed(go, "--nonull2")    && fprintf(ofp, "# null2 bias corrections:          off\n")                                                   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-Z")           && fprintf(ofp, "# sequence search space set to:    %.0f\n",           esl_opt_GetReal(go, "-Z"))             < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domZ")       && fprintf(ofp, "# domain search space set to:      %.0f\n",           esl_opt_GetReal(go, "--domZ"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--seed"))
  {
    if (esl_opt_GetInteger(go, "--seed") == 0 && fprintf(ofp, "# random number seed:              one-time arbitrary\n")                               < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
    else if (                               fprintf(ofp, "# random number seed set to:       %d\n",             esl_opt_GetInteger(go, "--seed"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  }
  if (esl_opt_IsUsed(go, "--tformat")    && fprintf(ofp, "# targ <seqfile> format asserted:  %s\n",             esl_opt_GetString(go, "--tformat"))    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (fprintf(ofp, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n\n")                                                    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  return eslOK;
}

static int get_hmm_buffer(hmmStream_t *stream,
                          int hmm_buffer_len,
                          int *nread,
                          hmmBuffer_t **hmms,
                          cudaHmmData_t *cuhmms,
                          outputInfo_t *outinfo) {

        int status = readHmmStream(stream, hmm_buffer_len, hmms, nread, outinfo->go, outinfo->abc);
#if 0
        sortHmm(SORT_ASC, *nread, hmms);
#endif
        hmm_buffer_convert(*nread, hmms, cuhmms);

        return status;
}

static int get_seq_buffer(int sortseq,
                          seqStream_t *stream,
                          int seq_buffer_len,
                          int *nread,
                          ESL_SQ **seqs,
                          cudaSeqData_t *cuseqs) {

        long long totlen = 0;

        int sstatus = readSeqStream(stream, seq_buffer_len, seqs, nread, &totlen);

        //printf("[%d], %s: read %d sequences, total length: %lld\n", omp_get_thread_num(), __func__, nread, totlen);

        if (sortseq) {
                sortSeq(SORT_DESC, *nread, seqs);
        }
        seq_buffer_concat(*nread, totlen, seqs, cuseqs);

        return sstatus;
}

static void proc_buffers(int nseq,
                         ESL_SQ **seqs,
                         cudaSeqData_t *cuseqs,
                         int nhmm,
                         hmmBuffer_t **hmms,
                         cudaHmmData_t *cuhmms,
                         slotPool_t *pool,
                         outputInfo_t *outinfo) {

        // global counter
        g_work_counter = 0;

        // search each of the <nhmm> models against all <nseq> sequences
        //printf("[%d], %s: launching taskloop, nslot: %d, nhmm: %d\n", omp_get_thread_num(), __func__, nslot, nhmm);

        const int nslot = pool->total_slots;

        int hmm_x_slot = DIV_UP(nhmm, nslot);
        int hmm_counter = 0;

        for (int node = 0; node < pool->numa_nodes; node++) {

                int node_slots = pool->fifo[node].size;

                // pointer to memory that physically resides on this node
                // (set_numa_bind() wqs used to allocate it in slotPoolCreate)
                const unsigned char *node_memory = pool->node_mem_ptr[node];

                //verify_allocation_locality(node_memory, node, "node_memory");

                // create a task with hmm_x_slot hmm-s for each slot on this node
                for (int i = 0; i < node_slots; i++) {

                        int beg_idx = hmm_counter;
                        int end_idx = MIN(beg_idx+hmm_x_slot, nhmm);

                        if (beg_idx >= nhmm) break; // No more work to assign

                        //printf("[%d], %s: submitting task on node: %d, nhmm: %d\n", omp_get_thread_num(), __func__, node, end_idx-beg_idx);

                        // this instructs OpenMP to schedule this task on a thread
                        // physically closest to node_memory[0].
                        #pragma omp task affinity(node_memory[0])
                        {
                                slotInfo_t *sinfo = slotGet(node, pool);
                                for(int ihmm = beg_idx; ihmm < end_idx; ihmm++) {
                                        process_seqs(sinfo,
                                                     cuseqs,
                                                     cuhmms->cuOP_h+ihmm,
                                                     hmms[ihmm],
                                                     nseq,
                                                     seqs,
                                                     outinfo);
                                }
                                slotPut(sinfo, pool);
                        }
                        hmm_counter += hmm_x_slot;
                }
        }
}

static int process_seqs(slotInfo_t *sinfo,
                        cudaSeqData_t *cuseqs,
                        oprofile_t *cuOP_h,
                        hmmBuffer_t *hmm,
                        int nseq,
                        ESL_SQ **seqs,
                        outputInfo_t *outinfo) {

        PUSH_RANGE(__func__, NVTX_GREEN);
        if (nseq) {

                int dev = sinfo->dev;
                cuFilterCtx_t *ctx = sinfo->ctx;
                cudaStream_t stream = sinfo->stream;

                ESL_GETOPTS *go = outinfo->go;

                CHECK_CUDA(cudaSetDevice(dev));

                optProfileHostToDev(dev, cuOP_h, sinfo->cuOP_d, stream);

                //printf("%d: launching kernel on GPU %d!\n", omp_get_thread_num(), dev);

                // H2D copy of profile data
                // for now, at read time, each  profile
                // is uploaded into each GPU memory

                // from p7_pipeline_Create()
                double F1 = ((go && esl_opt_IsOn(go, "--F1")) ? ESL_MIN(1.0, esl_opt_GetReal(go, "--F1")) : 0.02);
                double F2 = ( go                              ? ESL_MIN(1.0, esl_opt_GetReal(go, "--F2")) : 1e-3);
                double F3 = ( go                              ? ESL_MIN(1.0, esl_opt_GetReal(go, "--F3")) : 1e-5);

                //printf("F1: %lf, F2: %lf, F3: %lf\n", F1, F2, F3);
#if 0
                // wait for sequence buffer prefetch;
                // this is not strictly necessary as if a transfer hasn't
                // concluded the final parts will be fetched from host mem
                for(int i = 0; i < cuseqs->ndev; i++) {
                        if (cuseqs->devs[i] == dev) {
                                CHECK_CUDA(cudaStreamSynchronize(cuseqs->stream[i]));
                                break;
                        }
                }
#endif
                //double t = Wtime();

                //call cuda kernels on (cuseqs->[nseq, offs_d, seqs_d], cuOP_d)
                cuMSVFilter( ctx, sinfo->cuOP_d, F1, nseq, cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuBiasFilter(ctx, sinfo->cuOP_d, F1,       cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuVitFilter( ctx, sinfo->cuOP_d, F2,       cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuFwdFilter( ctx, sinfo->cuOP_d, F3,       cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuBckFilter( ctx, sinfo->cuOP_d,           cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);

                //t = Wtime()-t;
                //printf("time to process %lld seqs in device: %lf secs, model size: %d\n", nseq, t, hmm->om->M); fflush(stdout);
#if 0
                printf("%lld seqs passed MSV filter\n", ctx->msvPassNum_h[0]);
                printf("%lld seqs passed Bias filter\n", ctx->biasPassNum_h[0]);
                printf("%lld seqs passed Viterbi filter\n", ctx->vitPassNum_h[0]);
                printf("%lld seqs passed Forward filter\n", ctx->fwdPassNum_h[0]);
#endif
                long long npass = ctx->fwdPassNum_h[0];

                // g_do_proc_cpu_work always 1 unless we are timing a run with I/O, buffer prep and GPU processing only
                if (g_do_proc_cpu_work && npass) {
                        // copy xmx offsets of passed sequences
                        CHECK_CUDA(cudaMemcpyAsync(sinfo->xmxOff_h,
                                                   ctx->fwdXmxOff_d,
                                                   sizeof(*sinfo->xmxOff_h)*(npass+1),
                                                   cudaMemcpyDeviceToHost,
                                                   stream));

                        CHECK_CUDA(cudaStreamSynchronize(stream));

                        // copy back info of passed sequences:
                        // * indices
                        // * fwd scores
                        // * bckHasOwnScale_h
                        CHECK_CUDA(cudaMemcpyAsync(sinfo->fwdPassInd_h,
                                                   ctx->fwdPassInd_d,
                                                   sizeof(*sinfo->fwdPassInd_h)*npass,
                                                   cudaMemcpyDeviceToHost,
                                                   stream));
                        CHECK_CUDA(cudaMemcpyAsync(sinfo->fwdPassScr_h,
                                                   ctx->fwdPassScr_d,
                                                   sizeof(*sinfo->fwdPassScr_h)*npass,
                                                   cudaMemcpyDeviceToHost,
                                                   stream));
                        CHECK_CUDA(cudaMemcpyAsync(sinfo->bckHasOwnScale_h,
                                                   ctx->bckHasOwnScale_d,
                                                   sizeof(*sinfo->bckHasOwnScale_h)*npass,
                                                   cudaMemcpyDeviceToHost,
                                                   stream));

                        long long xmxBufLen = sinfo->xmxOff_h[npass];

                        size_t xmx_sz = sizeof(*sinfo->fwdXmxBuf_h)*xmxBufLen;
                        if (xmx_sz > sinfo->xmxBuf_alloc) {
#if 0
                                printf("[%d], %s: reallc'ing sinfo->[fwd|bck]XmxBuf_h from size %zu to %zu\n",
                                        omp_get_thread_num(), __func__, sinfo->xmxBuf_alloc, xmx_sz);
#endif
                                CHECK_CUDA(cudaFreeHost(sinfo->fwdXmxBuf_h));
                                CHECK_CUDA(cudaFreeHost(sinfo->bckXmxBuf_h));

                                sinfo->xmxBuf_alloc = xmx_sz;

                                CHECK_CUDA(cudaMallocHost((void  **)&sinfo->fwdXmxBuf_h, sinfo->xmxBuf_alloc));
                                CHECK_CUDA(cudaMallocHost((void  **)&sinfo->bckXmxBuf_h, sinfo->xmxBuf_alloc));
                        }

                        // copy xmx buffers of passed sequences
                        CHECK_CUDA(cudaMemcpyAsync(sinfo->fwdXmxBuf_h,
                                                   ctx->fwdXmxBuf_d,
                                                   sizeof(*sinfo->fwdXmxBuf_h)*xmxBufLen,
                                                   cudaMemcpyDeviceToHost,
                                                   stream));

                        CHECK_CUDA(cudaMemcpyAsync(sinfo->bckXmxBuf_h,
                                                   ctx->bckXmxBuf_d,
                                                   sizeof(*sinfo->bckXmxBuf_h)*xmxBufLen,
                                                   cudaMemcpyDeviceToHost,
                                                   stream));

                        CHECK_CUDA(cudaStreamSynchronize(stream));

                        // copy passed sequences data back on cpu in the
                        // buffers of the corresponding ESL_SQ structures

                        ESL_SQ **seqs_compact = (ESL_SQ **)Malloc(sizeof(*seqs_compact)*npass);
                        float *fwdPassScr = (float *)Malloc(sizeof(*fwdPassScr)*npass);
                        unsigned char *bckHasOwnScale = (unsigned char *)Malloc(sizeof(*bckHasOwnScale)*npass);

                        long long *xmxOff = (long long *)Malloc(sizeof(*xmxOff)*(npass+1));

                        memcpy(fwdPassScr, sinfo->fwdPassScr_h, sizeof(*fwdPassScr)*npass);
                        memcpy(bckHasOwnScale, sinfo->bckHasOwnScale_h, sizeof(*bckHasOwnScale)*npass);
                        memcpy(xmxOff, sinfo->xmxOff_h, sizeof(*xmxOff)*(npass+1));

                        for(int j = 0; j < npass; j++) {
                                seqs_compact[j] = seqs[sinfo->fwdPassInd_h[j]];
                        }

                        const long long xlen = sinfo->xmxOff_h[npass];

                        float *fwdXmxBuf = (float *)Malloc(sizeof(*fwdXmxBuf)*xlen);
                        float *bckXmxBuf = (float *)Malloc(sizeof(*bckXmxBuf)*xlen);

                        memcpy(fwdXmxBuf, sinfo->fwdXmxBuf_h, sizeof(*fwdXmxBuf)*xlen);
                        memcpy(bckXmxBuf, sinfo->bckXmxBuf_h, sizeof(*bckXmxBuf)*xlen);

                        #pragma omp atomic update relaxed
                        g_work_counter++;

                        #pragma omp task affinity(fwdXmxBuf[0])
                        finishSeqCpu(npass,
                                     seqs_compact,
                                     fwdPassScr,
                                     bckHasOwnScale,
                                     xmxOff,
                                     fwdXmxBuf,
                                     bckXmxBuf,
                                     hmm,
                                     outinfo);
                } // if (npass)

                // all of this just to report the correct
                // number of sequences that passed each filter
                // in the output ffs...
                //P7_OPROFILE *om  = p7_oprofile_Copy(hmm->om);
                //P7_PIPELINE *pli = p7_pipeline_Create(go, om->M, 100, FALSE, p7_SEARCH_SEQS);
                P7_PIPELINE *pli = p7_pipeline_Create(go, hmm->om->M, 100, FALSE, p7_SEARCH_SEQS);
                //P7_BG       *bg  = p7_bg_Create(outinfo->abc);

                pli->n_past_msv  = ctx->msvPassNum_h[0];
                pli->n_past_bias = ctx->biasPassNum_h[0];
                pli->n_past_vit  = ctx->vitPassNum_h[0];
                pli->n_past_fwd  = ctx->fwdPassNum_h[0];

                // the total number of sequences and residues
                // processed by a pipeline are accumulated in
                // in the pli structure by p7_pli_NewSeq();
                // in the CPU code this function is called
                // for every sequence while in the GPU path
                // it is called (above) only for those sequences
                // that pass Forward thus we need to set their values
                // here after the processing loop using the total
                // number of sequences processed in this buffer
                // and their total length
                pli->nseqs = nseq;
                pli->nres  = cuseqs->seqOff_m[nseq];

                // fold this task's hits and pipeline statistics into the model's
                // shared ones; no need for a critical
                // section as the pipeline is only updated here, with one
                // process_seqs() call per model
                p7_pipeline_Merge(hmm->pli, pli);

                //p7_oprofile_Destroy(om);
                p7_pipeline_Destroy(pli);
                //p7_bg_Destroy(bg);
        }

        POP_RANGE;

        return eslOK;
}

static int finishSeqCpu(int nseq,
                        ESL_SQ **seqs_compact,
                        float *fwdPassScr,
                        unsigned char *bckHasOwnScale,
                        long long *xmxOff,
                        float *fwdXmxBuf,
                        float *bckXmxBuf,
                        hmmBuffer_t *hmm,
                        outputInfo_t *outinfo) {

        PUSH_RANGE(__func__, NVTX_BLUE);
        if (nseq) {

                P7_OPROFILE *om  = NULL;
                P7_BG       *bg  = NULL;
                P7_PIPELINE *pli = NULL;
                P7_TOPHITS  *th  = NULL;

                // private profile, background model, pipeline and hit list for this task
                om  = p7_oprofile_Copy(hmm->om);
                bg  = p7_bg_Create(outinfo->abc);
                pli = p7_pipeline_Create(outinfo->go, om->M, 100, FALSE, p7_SEARCH_SEQS);
                th  = p7_tophits_Create();

                // Every work unit must judge candidate hits against the same search
                // space. At the default Z_setby == p7_ZSETBY_NTARGETS, p7_pli_NewSeq()
                // keeps resetting pli->Z to this unit's *running* sequence count, so
                // p7_pli_TargetReportable() depends on how the dynamic load balancer
                // happened to split the buffer. That varies run to run, so the set of
                // hits created (including ones later rejected) varies too -- and
                // p7_tophits_Targets() sizes its columns from the whole list, so the
                // output reflows. Merging is unaffected: the master pipeline keeps
                // Z_setby == p7_ZSETBY_NTARGETS and still accumulates the true total.
                if (outinfo->nseq_db > 0) {
                        pli->Z       = (double) outinfo->nseq_db;
                        pli->Z_setby = p7_ZSETBY_OPTION;   /* stops p7_pli_NewSeq overwriting Z */
                }

                if (!pli->do_biasfilter) {
                        p7_Fail("%s:%d: Pipeline path without Bias filter not yet implmenented in GPU!\n", __FILE__, __LINE__);
                }
                if (pli->mode == p7_SCAN_MODELS) {
                        p7_Fail("%s:%d: SCAN MODEL pipeline path not yet implmenented in GPU!\n", __FILE__, __LINE__);
                }

                p7_pli_NewModel(pli, om, bg);

                //t = Wtime();
                for(int i = 0; i < nseq; i++) {
                        // if there is a free thread give it
                        // the first half of the current workload

                        //printf("[%d], %s: g_work_counter: %d\n", omp_get_thread_num(), __FILE__, g_work_counter);

                        int work_cnt;

                        #pragma omp atomic read relaxed
                        work_cnt = g_work_counter;

                        if (work_cnt <= outinfo->num_threads && i < nseq-DYN_LOAD_BAL_MIN_BUF_SIZE) {

                                //printf("[%d]: splitting current workload of %d seqs!\n", omp_get_thread_num(), nseq);

                                #pragma omp atomic update relaxed
                                g_work_counter++;

                                const int nsub = (nseq-i)/2;

                                ESL_SQ **seqs_compact_sub = (ESL_SQ **)Malloc(sizeof(*seqs_compact_sub)*nsub);
                                float *fwdPassScr_sub = (float *)Malloc(sizeof(*fwdPassScr_sub)*nsub);
                                unsigned char *bckHasOwnScale_sub = (unsigned char *)Malloc(sizeof(*bckHasOwnScale_sub)*nsub);

                                memcpy(seqs_compact_sub, seqs_compact+i, sizeof(*seqs_compact_sub)*nsub);
                                memcpy(fwdPassScr_sub, fwdPassScr+i, sizeof(*fwdPassScr_sub)*nsub);
                                memcpy(bckHasOwnScale_sub, bckHasOwnScale+i, sizeof(*bckHasOwnScale_sub)*nsub);

                                long long *xmxOff_sub = (long long *)Malloc(sizeof(*xmxOff_sub)*(nsub+1));

                                for(int j = 0; j < nsub; j++) {
                                        xmxOff_sub[j] = xmxOff[i+j] - xmxOff[i];
                                }
                                xmxOff_sub[nsub] = xmxOff[i+nsub] - xmxOff[i];

                                const long long xoff = xmxOff[i];
                                const long long xlen = xmxOff[i+nsub] - xoff;

                                float *fwdXmxBuf_sub = (float *)Malloc(sizeof(*fwdXmxBuf)*xlen);
                                float *bckXmxBuf_sub = (float *)Malloc(sizeof(*bckXmxBuf)*xlen);

                                memcpy(fwdXmxBuf_sub, fwdXmxBuf+xoff, sizeof(*fwdXmxBuf_sub)*xlen);
                                memcpy(bckXmxBuf_sub, bckXmxBuf+xoff, sizeof(*bckXmxBuf_sub)*xlen);

                                #pragma omp task affinity(fwdXmxBuf_sub[0])
                                finishSeqCpu(nsub,
                                             seqs_compact_sub,
                                             fwdPassScr_sub,
                                             bckHasOwnScale_sub,
                                             xmxOff_sub,
                                             fwdXmxBuf_sub,
                                             bckXmxBuf_sub,
                                             hmm,
                                             outinfo);

                                i += nsub;
                        }

                        const float fwdsc = fwdPassScr[i];

                        // this accumulates pli->nseqs and pli->nres
                        // only for the passed sequences and they are
                        // overwritten after the loop with the correct value
                        // but I'll keep it here because if also sets:
                        //
                          // if (pli->Z_setby == p7_ZSETBY_NTARGETS && pli->mode == p7_SEARCH_SEQS) pli->Z = pli->nseqs;
                        //
                        p7_pli_NewSeq(pli, seqs_compact[i]);
                        p7_bg_SetLength(bg, seqs_compact[i]->n);
                        p7_oprofile_ReconfigLength(om, seqs_compact[i]->n);

                        // copy into p7 structures:
                        //   * fwd xmx buffer
                        //   * bck xmx buffer
                        //   * hasOwnScale

                        const long long xoff = xmxOff[i];
                        const long long xlen = xmxOff[i+1] - xoff;

                        p7_omx_GrowTo(pli->oxf, om->M, 0, seqs_compact[i]->n);
                        p7_omx_GrowTo(pli->oxb, om->M, 0, seqs_compact[i]->n);

                        if (xlen != (seqs_compact[i]->n+1)*6) {
                                p7_Fail("%s:%d: error, returned xmx cuda buffer has wrong size for sequence %d/%d  with length %ld, "
                                        "should be %ld instead of %lld\n", __FILE__, __LINE__, i, nseq, seqs_compact[i]->n, (seqs_compact[i]->n+1)*6, xlen);
                        }

                        memcpy(pli->oxf->xmx, fwdXmxBuf+xoff, sizeof(*pli->oxf->xmx)*xlen);
                        memcpy(pli->oxb->xmx, bckXmxBuf+xoff, sizeof(*pli->oxb->xmx)*xlen);

                        pli->oxf->M = om->M;
                        pli->oxf->L = seqs_compact[i]->n;
                        pli->oxf->has_own_scales = TRUE; // shouln't be necessary

                        pli->oxb->M = om->M;
                        pli->oxb->L = seqs_compact[i]->n;
                        pli->oxb->has_own_scales = bckHasOwnScale[i] ? TRUE : FALSE;

                        p7_PipelineTail(pli, om, bg, seqs_compact[i], NULL, th, fwdsc);

                        p7_pipeline_Reuse(pli);
                }
                //t = Wtime()-t;
                //printf("time to finish processing of %lld seqs on host: %lf secs, model size: %d\n", npass, t, hmm->om->M); fflush(stdout);
#if 0
                // Set in process_seqs()

                // the total number of sequences and residues
                // processed by a pipeline are accumulated in
                // in the pli structure by p7_pli_NewSeq();
                // in the CPU code this function is called
                // for every sequence while in the GPU path
                // it is called (above) only for those sequences
                // that pass Forward thus we need to set their values
                // here after the processing loop using the total
                // number of sequences processed in this buffer
                // and their total length
                pli->nseqs = nseq;
                pli->nres  = cuseqs->seqOff_m[nseq];
#endif
                // fold this task's hits and pipeline statistics into the model's shared ones
                // per-model lock
                omp_set_lock(&hmm->merge_lock);
                p7_tophits_Merge(hmm->th, th);
                omp_unset_lock(&hmm->merge_lock);

                p7_oprofile_Destroy(om);
                p7_bg_Destroy(bg);
                p7_pipeline_Destroy(pli);
                p7_tophits_Destroy(th);

                free(seqs_compact);
                free(fwdPassScr);
                free(bckHasOwnScale);
                free(xmxOff);
                free(fwdXmxBuf);
                free(bckXmxBuf);
        }
        POP_RANGE;

        #pragma omp atomic update relaxed
        g_work_counter--;

        return eslOK;
}

static void output_hmm(hmmBuffer_t *hmm,
                       FILE *ofp,
                       FILE *afp,
                       FILE *tblfp,
                       FILE *domtblfp,
                       FILE *pfamtblfp,
                       int tbl_header,
                       int domtbl_header,
                       outputInfo_t *outinfo) {

        ESL_GETOPTS  *go    = outinfo->go;
        ESL_ALPHABET *abc   = outinfo->abc;
        P7_OPROFILE  *om    = hmm->om;
        P7_TOPHITS   *th    = hmm->th;
        P7_PIPELINE  *pli   = hmm->pli;
        int           textw = outinfo->textw;

        CHECK_WRITE(fprintf(ofp, "Query:       %s  [M=%d]\n", om->name, om->M));
        if (om->acc)  CHECK_WRITE(fprintf(ofp, "Accession:   %s\n", om->acc));
        if (om->desc) CHECK_WRITE(fprintf(ofp, "Description: %s\n", om->desc));

        p7_tophits_SortBySortkey(th);
        p7_tophits_Threshold(th, pli);
        p7_tophits_Targets(ofp, th, pli, textw); CHECK_WRITE(fprintf(ofp, "\n\n"));
        p7_tophits_Domains(ofp, th, pli, textw); CHECK_WRITE(fprintf(ofp, "\n\n"));

        if (tblfp)     p7_tophits_TabularTargets(tblfp,    om->name, om->acc, th, pli, tbl_header);
        if (domtblfp)  p7_tophits_TabularDomains(domtblfp, om->name, om->acc, th, pli, domtbl_header);
        if (pfamtblfp) p7_tophits_TabularXfam(pfamtblfp, om->name, om->acc, th, pli);

        p7_pli_Statistics(ofp, pli, NULL);
        CHECK_WRITE(fprintf(ofp, "//\n"));

        /* Output the results in an MSA (-A option) */
        if (afp) {
                ESL_MSA *msa = NULL;

                if (p7_tophits_Alignment(th, abc, NULL, NULL, 0, p7_ALL_CONSENSUS_COLS, &msa) == eslOK)
                {
                        if (textw > 0) esl_msafile_Write(afp, msa, eslMSAFILE_STOCKHOLM);
                        else           esl_msafile_Write(afp, msa, eslMSAFILE_PFAM);

                        CHECK_WRITE(fprintf(ofp, "# Alignment of %d hits satisfying inclusion thresholds saved to: %s\n", msa->nseq, esl_opt_GetString(go, "-A")));
                }
                else { CHECK_WRITE(fprintf(ofp, "# No hits satisfy inclusion thresholds; no alignment saved\n")); }

                esl_msa_Destroy(msa);
        }

        p7_pipeline_Destroy(pli);
        p7_tophits_Destroy(th);
        p7_oprofile_Destroy(om);
        p7_bg_Destroy(hmm->bg);

        hmm->om = NULL;

        return;
}

static void write_hmm_buffer(int nhmm,
                              hmmBuffer_t **hmms,
                              outputInfo_t *outinfo) {

        PUSH_RANGE(__func__, NVTX_WHITE);

        FILE  *ofp       = outinfo->ofp;
        FILE  *afp       = outinfo->afp;
        FILE  *tblfp     = outinfo->tblfp;
        FILE  *domtblfp  = outinfo->domtblfp;
        FILE  *pfamtblfp = outinfo->pfamtblfp;

        size_t *o_sz       =               (size_t *)Malloc(sizeof(*o_sz      )*nhmm);
        size_t *a_sz       = (afp      ) ? (size_t *)Malloc(sizeof(*a_sz      )*nhmm) : NULL;
        size_t *tbl_sz     = (tblfp    ) ? (size_t *)Malloc(sizeof(*tbl_sz    )*nhmm) : NULL;
        size_t *domtbl_sz  = (domtblfp ) ? (size_t *)Malloc(sizeof(*domtbl_sz )*nhmm) : NULL;
        size_t *pfamtbl_sz = (pfamtblfp) ? (size_t *)Malloc(sizeof(*pfamtbl_sz)*nhmm) : NULL;

        char **o_buf       =               (char **)Malloc(sizeof(*o_buf      )*nhmm);
        char **a_buf       = (afp      ) ? (char **)Malloc(sizeof(*a_buf      )*nhmm) : NULL;
        char **tbl_buf     = (tblfp    ) ? (char **)Malloc(sizeof(*tbl_buf    )*nhmm) : NULL;
        char **domtbl_buf  = (domtblfp ) ? (char **)Malloc(sizeof(*domtbl_buf )*nhmm) : NULL;
        char **pfamtbl_buf = (pfamtblfp) ? (char **)Malloc(sizeof(*pfamtbl_buf)*nhmm) : NULL;

        // generate per-query output in memory, in parallel
        int need_tbl_header    = (tblfp    && !outinfo->tbl_header_done);
        int need_domtbl_header = (domtblfp && !outinfo->domtbl_header_done);

        #pragma omp taskloop
        for(int i = 0; i < nhmm; i++) {

                FILE *mem_ofp       =               Open_memstream(o_buf       + i, o_sz       + i);
                FILE *mem_afp       = (afp      ) ? Open_memstream(a_buf       + i, a_sz       + i) : NULL;
                FILE *mem_tblfp     = (tblfp    ) ? Open_memstream(tbl_buf     + i, tbl_sz     + i) : NULL;
                FILE *mem_domtblfp  = (domtblfp ) ? Open_memstream(domtbl_buf  + i, domtbl_sz  + i) : NULL;
                FILE *mem_pfamtblfp = (pfamtblfp) ? Open_memstream(pfamtbl_buf + i, pfamtbl_sz + i) : NULL;

                output_hmm(hmms[i],
                           mem_ofp, mem_afp, mem_tblfp,
                           mem_domtblfp, mem_pfamtblfp,
                           (i == 0) && need_tbl_header,
                           (i == 0) && need_domtbl_header,
                           outinfo);

                               fclose(mem_ofp      );
                if (afp      ) fclose(mem_afp      );
                if (tblfp    ) fclose(mem_tblfp    );
                if (domtblfp ) fclose(mem_domtblfp );
                if (pfamtblfp) fclose(mem_pfamtblfp);
        }

        // header (if any) has now been emitted into query 0's buffer
        if (nhmm > 0) {
                if (need_tbl_header)    outinfo->tbl_header_done    = 1;
                if (need_domtbl_header) outinfo->domtbl_header_done = 1;
        }

        // serialize the writes to files

        for(int i = 0; i < nhmm; i++) {

                               Fwrite(o_buf[i],       1, o_sz[i],       ofp);
                if (afp      ) Fwrite(a_buf[i],       1, a_sz[i],       afp);
                if (tblfp    ) Fwrite(tbl_buf[i],     1, tbl_sz[i],     tblfp);
                if (domtblfp ) Fwrite(domtbl_buf[i],  1, domtbl_sz[i],  domtblfp);
                if (pfamtblfp) Fwrite(pfamtbl_buf[i], 1, pfamtbl_sz[i], pfamtblfp);

                               free(o_buf[i]      );
                if (afp      ) free(a_buf[i]      );
                if (tblfp    ) free(tbl_buf[i]    );
                if (domtblfp ) free(domtbl_buf[i] );
                if (pfamtblfp) free(pfamtbl_buf[i]);
        }

                       free(o_sz      );
        if (afp      ) free(a_sz      );
        if (tblfp    ) free(tbl_sz    );
        if (domtblfp ) free(domtbl_sz );
        if (pfamtblfp) free(pfamtbl_sz);

                       free(o_buf      );
        if (afp      ) free(a_buf      );
        if (tblfp    ) free(tbl_buf    );
        if (domtblfp ) free(domtbl_buf );
        if (pfamtblfp) free(pfamtbl_buf);

        POP_RANGE;

        return;
}

static int omp_master(ESL_GETOPTS *go, config_t *cfg) {

        FILE            *ofp      = stdout;            /* results output file (-o)                        */
        FILE            *afp      = NULL;              /* alignment output file (-A)                      */
        FILE            *tblfp    = NULL;              /* output stream for tabular per-seq (--tblout)    */
        FILE            *domtblfp = NULL;              /* output stream for tabular per-dom (--domtblout) */
        FILE            *pfamtblfp= NULL;              /* output stream for pfam tabular output (--pfamtblout)    */
        P7_HMMFILE      *hfp      = NULL;              /* open input HMM file                             */
        char             errbuf[eslERRBUFSIZE];
        //ESL_SQFILE *dbfp = NULL;
        P7_HMM          *hmm      = NULL;              /* one HMM query                                   */
        ESL_ALPHABET    *abc      = NULL;              /* digital alphabet                                */
        int              dbfmt    = eslSQFILE_UNKNOWN; /* format code for sequence database file          */
        int              textw    = 0;
        int              status   = eslOK;
        int              hstatus  = eslOK;
        int              sstatus  = eslOK;

        int ndev = cfg->ndev;
        int *devs = cfg->devs;

        if (esl_opt_GetBoolean(go, "--notextw")) textw = 0;
        else                                     textw = esl_opt_GetInteger(go, "--textw");

        if (esl_opt_IsOn(go, "--tformat")) {
                dbfmt = esl_sqio_EncodeFormat(esl_opt_GetString(go, "--tformat"));
                if (dbfmt == eslSQFILE_UNKNOWN) p7_Fail("%s is not a recognized sequence database file format\n", esl_opt_GetString(go, "--tformat"));
        }

        /* Open the query profile HMM file */
        status = p7_hmmfile_Open(cfg->hmmfile, NULL, &hfp, errbuf);
        if      (status == eslENOTFOUND) p7_Fail("File existence/permissions problem in trying to open HMM file %s.\n%s\n", cfg->hmmfile, errbuf);
        else if (status == eslEFORMAT)   p7_Fail("File format problem in trying to open HMM file %s.\n%s\n",                cfg->hmmfile, errbuf);
        else if (status != eslOK)        p7_Fail("Unexpected error %d in opening HMM file %s.\n%s\n",               status, cfg->hmmfile, errbuf);

        /* Open the results output files */
        if (esl_opt_IsOn(go, "-o"))          { if ((ofp      = fopen(esl_opt_GetString(go, "-o"), "w")) == NULL) p7_Fail("Failed to open output file %s for writing\n",    esl_opt_GetString(go, "-o")); }
        if (esl_opt_IsOn(go, "-A"))          { if ((afp      = fopen(esl_opt_GetString(go, "-A"), "w")) == NULL) p7_Fail("Failed to open alignment file %s for writing\n", esl_opt_GetString(go, "-A")); }
        if (esl_opt_IsOn(go, "--tblout"))    { if ((tblfp    = fopen(esl_opt_GetString(go, "--tblout"),    "w")) == NULL)  esl_fatal("Failed to open tabular per-seq output file %s for writing\n", esl_opt_GetString(go, "--tblout")); }
        if (esl_opt_IsOn(go, "--domtblout")) { if ((domtblfp = fopen(esl_opt_GetString(go, "--domtblout"), "w")) == NULL)  esl_fatal("Failed to open tabular per-dom output file %s for writing\n", esl_opt_GetString(go, "--domtblout")); }
        if (esl_opt_IsOn(go, "--pfamtblout")){ if ((pfamtblfp = fopen(esl_opt_GetString(go, "--pfamtblout"), "w")) == NULL)  esl_fatal("Failed to open pfam-style tabular output file %s for writing\n", esl_opt_GetString(go, "--pfamtblout")); }

        /* <abc> is not known 'til first HMM is read. */
        hstatus = p7_hmmfile_Read(hfp, &abc, &hmm);
        if (hstatus != eslOK) {
                p7_Fail("Failed to read first HMM from %s\n", cfg->hmmfile);
        }
        /* One-time initializations after alphabet <abc> becomes known */
        output_header(ofp, go, cfg->hmmfile, cfg->dbfile);
        p7_hmm_Destroy(hmm);
        p7_hmmfile_Close(hfp);

        // load the hmm file and setup the structures
        // required for parallel read, if possible;
        hmmStream_t *hmm_stream = openHmmStream(cfg->hmmfile);

        // if the HMM file is indexable then
        // we'll read it in parallel, so ignore
        // the hmm_buffer option and read all of them
        // at once; otherwise use the option value
        int hmm_buffer_len = (hmm_stream->indexable) ? hmm_stream->ntot+1 : // +1 to trigger eslEOF after the first read
                                                       esl_opt_GetInteger(go, "--hmm_buffer");

        seqStream_t *seq_stream = openSeqStream(cfg->dbfile, p7_SEQDBENV, abc, dbfmt);

        // if the SEQ file is indexable then
        // we'll read it in parallel, so ignore
        // the seq_buffer option and read all of them
        // at once; otherwise use the option value
        int seq_buffer_len = (seq_stream->indexable) ? seq_stream->ntot+1 : // +1 to trigger eslEOF after the first read
                                                       esl_opt_GetInteger(go, "--seq_buffer");

        int req_threads = esl_opt_GetInteger(go, "--cpu");

        // host-side buffers

        // sequence buffers: the current one is processed while the next
        // one is filled from the file, then the two are swapped

        int nseq_curr = 0;
        int nseq_next = 0;

        ESL_SQ **seqs_curr = NULL;
        ESL_SQ **seqs_next = NULL;

        ESL_ALLOC(seqs_curr, sizeof(ESL_SQ*) * seq_buffer_len);
        ESL_ALLOC(seqs_next, sizeof(ESL_SQ*) * seq_buffer_len);

        for(int i = 0; i < seq_buffer_len; i++) {

                seqs_curr[i] = esl_sq_CreateDigital(abc);
                seqs_next[i] = esl_sq_CreateDigital(abc);
                esl_sq_GrowTo(seqs_curr[i], SEQ_PRESIZE);
                esl_sq_GrowTo(seqs_next[i], SEQ_PRESIZE);
        }

        int nhmm_curr = 0;
        int nhmm_next = 0;

        // model buffers, current and next as above
        hmmBuffer_t **hmms_curr     = NULL;
        hmmBuffer_t **hmms_next     = NULL;
        hmmBuffer_t  *hmms_curr_mem = NULL;
        hmmBuffer_t  *hmms_next_mem = NULL;

        ESL_ALLOC(hmms_curr,     sizeof(hmmBuffer_t*) * hmm_buffer_len);
        ESL_ALLOC(hmms_next,     sizeof(hmmBuffer_t*) * hmm_buffer_len);

        ESL_ALLOC(hmms_curr_mem, sizeof(hmmBuffer_t ) * hmm_buffer_len);
        ESL_ALLOC(hmms_next_mem, sizeof(hmmBuffer_t ) * hmm_buffer_len);

        for(int i = 0; i < hmm_buffer_len; i++) {

                hmms_curr[i] = hmms_curr_mem + i;
                hmms_next[i] = hmms_next_mem + i;

                hmms_curr[i]->pli = NULL;
                hmms_curr[i]->th  = NULL;
                hmms_curr[i]->om  = NULL;
                hmms_curr[i]->bg  = NULL;
                omp_init_lock(&hmms_curr[i]->merge_lock);

                hmms_next[i]->pli = NULL;
                hmms_next[i]->th  = NULL;
                hmms_next[i]->om  = NULL;
                hmms_next[i]->bg  = NULL;
                omp_init_lock(&hmms_next[i]->merge_lock);
        }

        // set global debug knobs
        g_do_proc_work     = esl_opt_IsUsed(go, "--dry-run-noproc"  ) ? 0 : 1;
        g_do_proc_cpu_work = esl_opt_IsUsed(go, "--dry-run-gpu-only") ? 0 : 1;

        const int nstream = esl_opt_GetInteger(go, "--nstream");
        const int sortseq = esl_opt_IsUsed(go, "--sortseq") ? 1 : 0;
        const int verbose = esl_opt_IsUsed(go, "-v") ? 1 : 0;

        const int nslot = ndev*nstream;
        if (req_threads < nslot) {
                req_threads = nslot;
        }
        // what the functions that process the buffers and write the results need to know
        outputInfo_t outinfo = {
                .go          = go,
                .abc         = abc,
                .ofp         = ofp,
                .afp         = afp,
                .tblfp       = tblfp,
                .domtblfp    = domtblfp,
                .pfamtblfp   = pfamtblfp,
                .textw       = textw,
                .num_threads = req_threads,
                .nseq_db     = (!esl_opt_IsOn(go, "-Z") && seq_stream->indexable) ? seq_stream->ntot : 0,
        };

        #pragma omp parallel for num_threads(ndev)
        for(int d = 0; d < ndev; d++) {
                CHECK_CUDA(cudaSetDevice(devs[d]));
                CHECK_CUDA(cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync));
        }

        if (verbose) {

                const char *omp_places = getenv("OMP_PLACES");

                const char *omp_bind_strings[] = {"false", "sysdef", "master", "close", "spread"};
                omp_proc_bind_t omp_bind = omp_get_proc_bind();

                const int pinned_thr = (omp_places != NULL) &&
                                       (omp_bind != omp_proc_bind_false);
                // print GPU in use
                struct cudaDeviceProp props;

                printf("\nUsing GPU(s):\n");
                for(int d = 0; d < ndev; d++) {
                        CHECK_CUDA(cudaSetDevice(devs[d]));

                        CHECK_CUDA(cudaGetDeviceProperties(&props, devs[d]));
                        printf("\t%2d (%s, %d SMs, %d th/SM max, CC %d.%d, ECC %s)\n",
                                cfg->devs_pci_id[d], props.name, props.multiProcessorCount,
                                props.maxThreadsPerMultiProcessor,
                                props.major, props.minor,
                                props.ECCEnabled?"on":"off");
                }
                printf("\n");

                printf("Streams:\n");
                printf("\t     total: %d\n", ndev*nstream);
                printf("\tper device: %d\n", nstream);
                printf("\n");

                printf("Running with:\n");
                printf("\topenmp threads: %d (%s, places: \"%s\", bind: \"%s\")\n",
                        req_threads, pinned_thr ? "pinned" : "unpinned",
                        omp_places ? omp_places : "",
                        omp_bind_strings[omp_bind]);

                if (!pinned_thr) {
                        printf("\t(for best performance on a multi-socket machine try\n"
                               "\trunning with OMP_PLACES=sockets OMP_PROC_BIND=close)\n");
                }

                printf("\tdynamic workload splitting, min buf size: %d\n", DYN_LOAD_BAL_MIN_BUF_SIZE);
                printf("\tinitial alloc size for seqlens: %d\n", INITIAL_SEQLEN_ALLOC_SIZE);
                printf("\tsequence buffers sort: %s\n", sortseq ? "on" : "off");
                if (seq_stream->indexable) {
                        printf("\tseq records: %d (indexable, single parallel load)\n", seq_stream->ntot);
                } else {
                        printf("\tseq source: binary/pressed (serial load)\n");
                }
                printf("\tseq buffer length: %d\n", seq_buffer_len);
                if (hmm_stream->indexable) {
                        printf("\thmm records: %d (indexable, single parallel load)\n", hmm_stream->ntot);
                } else {
                        printf("\thmm source: binary/pressed (serial load)\n");
                }
                printf("\thmm buffer length: %d\n", hmm_buffer_len);
                if      (!g_do_proc_work)     { printf("\tDRY RUN - skip GPU/CPU processing\n"); }
                else if (!g_do_proc_cpu_work) { printf("\tDRY RUN - do GPU but skip CPU processing\n"); }
                //printf("omp_get_max_task_priority(): %d\n", omp_get_max_task_priority());
                printf("\n");
        }

        PUSH_RANGE("Allocate CUDA buffers", NVTX_PURPLE);

        cudaSeqData_t *cuseqs_curr = NULL;
        cudaSeqData_t *cuseqs_next = NULL;
        cudaHmmData_t *cuhmms_curr = NULL;
        cudaHmmData_t *cuhmms_next = NULL;

        #pragma omp parallel num_threads(req_threads)
        #pragma omp single
        {
                #pragma omp task
                cuseqs_curr = getCudaSeqbuf(ndev, devs, seq_buffer_len, INITIAL_SEQLEN_ALLOC_SIZE);

                #pragma omp task
                cuseqs_next = getCudaSeqbuf(ndev, devs, seq_buffer_len, INITIAL_SEQLEN_ALLOC_SIZE);

                #pragma omp task
                cuhmms_curr = getCudaHmmbuf(hmm_buffer_len);

                #pragma omp task
                cuhmms_next = getCudaHmmbuf(hmm_buffer_len);
        }

        optProfileInit(devs[0]);

        double t_setup = Wtime();

        slotPool_t *pool = NULL;

        #pragma omp parallel num_threads(req_threads)
        #pragma omp single
        {
                #pragma omp task
                pool = slotPoolCreate(ndev, devs, nstream, seq_buffer_len,
                                      INITIAL_SEQLEN_ALLOC_SIZE, INITIAL_DEV_OPROFILE_SIZE);

                // first model buffer
                #pragma omp task
                hstatus = get_hmm_buffer(hmm_stream, hmm_buffer_len, &nhmm_curr, hmms_curr, cuhmms_curr, &outinfo);

                // first sequence buffer
                #pragma omp task
                sstatus = get_seq_buffer(sortseq, seq_stream, seq_buffer_len, &nseq_curr, seqs_curr, cuseqs_curr);
        }

        POP_RANGE;

        t_setup = Wtime()-t_setup;

        long long nhmm_buf_processed = 0;

        if (verbose) {
                printf("Setup done, starting processing...\n\n");
                fflush(stdout);
        }

        PUSH_RANGE("Compute loop", NVTX_GREEN);

        double t_proc = Wtime();

        #pragma omp parallel num_threads(req_threads)
        {
                #pragma omp single
                {
                        // true if the first read returned the whole sequence file: the
                        // same buffer then serves every model buffer, and no other
                        // sequence buffer is read or swapped in
                        const int single_seq_buf = (sstatus == eslEOF);

                        // if the last get_hmm_buffer() returned EOF only one more iteration remains
                        int last_hmm_it = (hstatus == eslEOF);

                        while(1) {
                                // don't go thorough the overhead of generating no-op tasks
                                if (nhmm_next > 0 || !last_hmm_it) {
                                        #pragma omp task
                                        {
                                                if(nhmm_next > 0) { // write the results of the previous model buffer, if there is one
                                                        write_hmm_buffer(nhmm_next, hmms_next, &outinfo);
                                                }
                                                nhmm_next = 0;
                                                if (!last_hmm_it) { // more models in the file: prefetch the next buffer
                                                        hstatus = get_hmm_buffer(hmm_stream, hmm_buffer_len, &nhmm_next, hmms_next, cuhmms_next, &outinfo);
                                                }
                                        }
                                }

                                // if the last get_seq_buffer() returned EOF only one more iteration remains
                                int last_seq_it = (sstatus == eslEOF);

                                while (1) {
                                        #pragma omp taskgroup
                                        {
                                                // don't fill another seq buffer if we are at the last
                                                // iteration of both the sequences and models loops
                                                // (we would re-read the initial part of the file and
                                                // won't use it)
                                                if (!last_seq_it || !last_hmm_it) {
                                                        // (with a single sequence buffer there is nothing to prefetch)
                                                        if(!single_seq_buf) {
                                                                #pragma omp task
                                                                sstatus = get_seq_buffer(sortseq, seq_stream, seq_buffer_len, &nseq_next, seqs_next, cuseqs_next);
                                                        }
                                                }

                                                // generates "nslot" stasks
                                                if (g_do_proc_work) { // always 1 unless we are timing a run with I/O and buffer prep only
                                                        proc_buffers(nseq_curr, seqs_curr, cuseqs_curr, nhmm_curr, hmms_curr, cuhmms_curr, pool, &outinfo);
                                                }
                                        }
                                        // end of the taskgroup: the next sequence buffer is loaded and
                                        // all work units of this iteration are done

                                        if(!single_seq_buf) {
                                                swap_int(&nseq_curr, &nseq_next);
                                                swap_ptr((void **)&seqs_curr, (void **)&seqs_next);
                                                swap_ptr((void **)&cuseqs_curr, (void **)&cuseqs_next);
                                        }

                                        // if this was the last it exit; otherwise if the get_seq_buffer() above
                                        // read the last part of the sequence file make the next iteration final
                                        if (last_seq_it) break;
                                        last_seq_it = (sstatus == eslEOF);
                                }

                                #pragma omp taskwait

                                if (verbose) {
                                        nhmm_buf_processed += nhmm_curr;
                                        printf("\rmodels processed: %6lld", nhmm_buf_processed);
                                        fflush(stdout);
                                }

                                swap_int(&nhmm_curr, &nhmm_next);
                                swap_ptr((void **)&hmms_curr, (void **)&hmms_next);
                                swap_ptr((void **)&cuhmms_curr, (void **)&cuhmms_next);

                                // if this was the last it exit; otherwise if the get_hmm_buffer() above
                                // read the last part of the model file make the next iteration final
                                if (last_hmm_it) break;
                                last_hmm_it = (hstatus == eslEOF);
                        }
                } // single
        } // parallel

        t_proc = Wtime()-t_proc;

        POP_RANGE;

        double t_cleanup = Wtime();

        #pragma omp parallel num_threads(req_threads)
        #pragma omp single
        {
                #pragma omp task
                {
                        PUSH_RANGE("Generate output", NVTX_YELLOW);

                        // output for the last, partially filled model buffer
                        //write_hmm_buffer(nhmm_curr, hmms_curr, &outinfo);
                        if (nhmm_next) {
                                write_hmm_buffer(nhmm_next, hmms_next, &outinfo);
                        }

                        /* Terminate outputs... any last words?
                         */
                        if (tblfp)    p7_tophits_TabularTail(tblfp,    "hmmsearch", p7_SEARCH_SEQS, cfg->hmmfile, cfg->dbfile, go);
                        if (domtblfp) p7_tophits_TabularTail(domtblfp, "hmmsearch", p7_SEARCH_SEQS, cfg->hmmfile, cfg->dbfile, go);
                        if (pfamtblfp) p7_tophits_TabularTail(pfamtblfp,"hmmsearch", p7_SEARCH_SEQS, cfg->hmmfile, cfg->dbfile, go);
                        if (ofp) {
                                if (fprintf(ofp, "[ok]\n") < 0) {
                                        p7_Fail("%s:%d: fatal exception\n", __FILE__, __LINE__);
                                }
                        }
                        POP_RANGE;

                        PUSH_RANGE("Cleanup hmmer data", NVTX_PURPLE);

                        for(int i = 0; i < hmm_buffer_len; i++) {
                                omp_destroy_lock(&hmms_curr[i]->merge_lock);
                                omp_destroy_lock(&hmms_next[i]->merge_lock);
                        }

                        free(hmms_curr); free(hmms_curr_mem);
                        free(hmms_next); free(hmms_next_mem);

                        for(int i = 0; i < seq_buffer_len; i++) {
                                esl_sq_Destroy(seqs_curr[i]);
                                esl_sq_Destroy(seqs_next[i]);
                        }
                        free(seqs_curr);
                        free(seqs_next);

                        closeHmmStream(hmm_stream);
                        closeSeqStream(seq_stream);

                        esl_alphabet_Destroy(abc);

                        if (ofp != stdout) fclose(ofp);
                        if (afp)           fclose(afp);
                        if (tblfp)         fclose(tblfp);
                        if (domtblfp)      fclose(domtblfp);
                        if (pfamtblfp)     fclose(pfamtblfp);
                        POP_RANGE;
                }

                #pragma omp task
                destroyCudaSeqbuf(cuseqs_curr);

                #pragma omp task
                destroyCudaSeqbuf(cuseqs_next);

                #pragma omp task
                destroyCudaHmmbuf(cuhmms_curr);

                #pragma omp task
                destroyCudaHmmbuf(cuhmms_next);

                #pragma omp task
                slotPoolDestroy(pool);
        }

        t_cleanup = Wtime()-t_cleanup;
        if (verbose) {
                printf("\n\n");
                printf("Total      setup time: %8.2lf secs\n", t_setup);
                printf("Total processing time: %8.2lf secs\n", t_proc);
                printf("Total    cleanup time: %8.2lf secs\n", t_cleanup);
        }

        return eslOK;
ERROR:
        return eslFAIL;
}

int main(int argc, char **argv) {

        ESL_GETOPTS *go       = NULL;
        config_t    cfg;
        int         status   = eslOK;

        impl_Init();      /* processor specific initialization */
        p7_FLogsumInit(); /* we're going to use table-driven Logsum() approximations at times */

        /* Initialize what we can in the config structure (without knowing the alphabet yet)
         */
        cfg.hmmfile    = NULL;
        cfg.dbfile     = NULL;

        /* glibc hands freed heap memory back to the kernel between the per-item
         * allocations of the loaders and the tail tasks; on many-core machines the
         * refaults and the mmap_lock traffic they cause dominate (measured: 44 s of
         * kernel time and 2.2 M minor faults in a GH200 run). Keep freed memory in
         * the arenas and grow them in large steps instead. */
        mallopt(M_TRIM_THRESHOLD, 1L << 30);        /* never trim below 1 GB of free top */
        mallopt(M_TOP_PAD,        256L << 20);      /* grow heaps 256 MB at a time */
        mallopt(M_MMAP_THRESHOLD, 32L << 20);       /* glibc's max; big arrays stay in the arenas */

        process_commandline(argc, argv, &go, &cfg.hmmfile, &cfg.dbfile);

        /* Confine this process to its GPUs before any CUDA call, so the runtime and
         * Unified Memory never initialize on non-owned GPUs (esp. the default dev 0).
         * CUDA_VISIBLE_DEVICES / CUDA_DEVICE_ORDER are latched at CUDA init. */
        {
                // handle both "--gpu X --ngpu Y" and "--gpu-list A,B,..." cases
                // and return the number of GPUs to use and their nvidia-smi index(es)
                cfg.ndev = getGpuList(go, &cfg.devs_pci_id);

                // sequential 0,...,ndev-1 indices used after CUDA_VISIBLE_DEVICES
                cfg.devs = (int *)Malloc(sizeof(*cfg.devs)*cfg.ndev);

                int off = 0;
                char gpuList[256];
                for(int i = 0; i < cfg.ndev; i++) {
                        cfg.devs[i] = i;
                        off += snprintf(gpuList+off,
                                        sizeof(gpuList)-off,
                                        i ? ",%d" : "%d",
                                        cfg.devs_pci_id[i]);
                }

                setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID", 1); /* CVD indices == nvidia-smi/PCI order */
                setenv("CUDA_VISIBLE_DEVICES", gpuList, 1);   /* e.g. "2,3" */
        }

        status = omp_master(go, &cfg);

        free(cfg.devs);
        free(cfg.devs_pci_id);

        esl_getopts_Destroy(go);

        return status;
}

#if 0
static void print_esl_sq(ESL_SQ *s) {

        printf("s->name: %s\n", s->name);
        printf("s->acc: %s\n", s->acc);
        printf("s->desc: %s\n", s->desc);

        printf("s->taxid: %d\n", s->tax_id);

        printf("s->seq: %p, len: %ld", s->seq, s->n); /* sequence [0..n-1], or NULL if digital            */
        if (s->seq) {
                printf(": ");
                for(int i = 0; i < s->n; i++) {
                        printf("%c", s->seq[i]);
                }
        }
        printf("\n");

        printf("s->dsq: %p, len: %ld", s->dsq, s->n); /* digitized sequence [1..n], or NULL if text       */
        if (s->dsq) {
                printf(":");
                for(int i = 0; i < s->n; i++) {
                        printf(" %u", s->dsq[1+i]);
                }
        }
        printf("\n");

          printf("s->ss: %p\n", s->ss);             /* optional sec structure [0..n-1], [1..n], or NULL */

        /* Source-tracking coordinate info for:                       seq       subseq     window     info */
        /*                                                           ----       ------     ------    ----- */
        printf("s->start: %ld\n", s->start);  /* coord of seq[0],dsq[1] on source  [1..L]    1      1<=i<=L    1<=i<=L      0   */
        printf("s->end: %ld\n", s->end);      /* coord of seq[n-1],dsq[n] on source[1..L]    L      1<=j<=L    1<=j<=L      0   */
        printf("s->C: %ld\n", s->C);          /* # of context residues for a window          0            0        n-W      0   */
        printf("s->W: %ld\n", s->W);          /* window width                                L            n        n-C      0   */
        printf("s->L: %ld\n", s->L);          /* source sequence length in residues          L     L (or -1)   L (or -1)    L   */

        /* and   n: length of seq (or dsq) and ss actually stored:      L   abs(j-i)+1        C+W      0   */
        /* In all the above bookkeeping, a -1 means "unknown" */
        printf("s->source: %s\n", s->source);  /* name of the source of a subseq/window; or MSA name; or ""*/

        /* Memory allocation bookkeeping:  (all inclusive of \0;  >= strlen()+1)     */
        printf("s->nalloc: %d\n", s->nalloc);          /* allocated length of name                         */
        printf("s->aalloc: %d\n", s->aalloc);          /* allocated length of accession                    */
        printf("s->dalloc: %d\n", s->dalloc);          /* allocated length of description                  */
        printf("s->salloc: %ld\n", s->salloc);        /* alloc for seq or dsq, and ss if present          */
        printf("s->srcalloc: %d\n", s->srcalloc);      /* allocated length for source name                 */

        /* Disk-tracking offset bookkeeping:                                         */
        printf("s->idx: %ld\n", s->idx);      /* ctr for which # seq this is; -1 if not counting   */
        printf("s->roff: %ld\n", s->roff);    /* record offset (start of record); -1 if none       */
        printf("s->hoff: %ld\n", s->hoff);    /* offset to last byte of header; -1 if unknown      */
        printf("s->doff: %ld\n", s->doff);    /* data offset (start of sequence data); -1 if none  */
        printf("s->eoff: %ld\n", s->eoff);    /* offset to last byte of record; -1 if unknown      */

        /* Optional information for extra residue markups.
        * The number of them, and their tags are arbitrary
        */
        printf("s->xr_tag: %p, len: %d", s->xr_tag, s->nxr);          /* markup tags for extra residue markups [0..ntr-1][free-text], [0..ntr-1][free-text], or NULL */
        if (s->xr_tag) {
                printf(":\n");
                for(int i = 0; i < s->nxr; i++) {
                        printf("%s\n", s->xr_tag[i]);
                }
        }
        printf("\n");

        printf("s->xr: %p, len: %d", s->xr, s->nxr);          /* annotations for extra residue markups [0..ntr-1][0..n-1],    [0..ntr-1][1..n],      or NULL */
        if (s->xr) {
                printf(":\n");
                for(int i = 0; i < s->nxr; i++) {
                        printf("%s\n", s->xr[i]);
                }
        }
        printf("\n");

        /* Copy of a pointer to the alphabet, if digital mode */
        printf("s->abc: %p\n", s->abc); /* reference to the alphabet for <dsq>              */

        return;
}
#endif

#if 0
static void printOprofile(P7_OPROFILE *om) {

        printf("om->M: %d\n", om->M);
        printf("om->abc->Kp: %d\n", om->abc->Kp);

        const int nqb = (om->M+15)/16;

        printf("SSV/MSV data:\n\n");

        printf("rbv:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                printf("rbv[%2d]:", i);

                const unsigned char *__ucptr = (unsigned char *)om->rbv[i];
                for(int j = 0; j < om->M; j++) {
                        printf(" %3d", __ucptr[(j%nqb)*16 + (j/nqb)]);
                }
                printf("\n");
        }

        printf("sbv:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                printf("sbv[%2d]:", i);

                const unsigned char *__ucptr = (unsigned char *)om->sbv[i];
                for(int j = 0; j < om->M; j++) {
                        printf(" %3d", __ucptr[(j%nqb)*16 + (j/nqb)]);
                }
                printf("\n");
        }

        printf("sbv strided:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                printf("sbv[%2d]:", i);

                const unsigned char *__ucptr = (unsigned char *)om->sbv[i];
                for(int j = 0; j < om->M; j++) {
                        printf(" %3d", __ucptr[j]);
                }
                printf("\n");
        }

        printf("Degen map for alph:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                for(int j = 0; j < om->abc->K; j++) {
                        printf(" %d", om->abc->degen[i][j]);
                }
                printf("\n");
        }


        printf("Viterbi data:\n\n");

        printf("base_w: %d\n", om->base_w);
        printf("ddbound_w: %d\n", om->ddbound_w);
        printf("scale_w: %f\n", om->scale_w);

        const int nqw = (om->M+7)/8;

        printf("xw:\n");
        for(int i = 0; i < p7O_NXSTATES; i++) {
                for(int j = 0; j < p7O_NXTRANS; j++) {
                        printf(" %6d", om->xw[i][j]);
                }
                printf("\n");
        }

        printf("twv strided:\n");
        for(int i = 0; i < nqw; i++) {

                printf("twv[%2d]:\n", i);
                for(int j = 0; j < p7O_NTRANS-1; j++) {

                        const short *__sptr = (short *)(om->twv + i*(p7O_NTRANS-1) + j);
                        for(int k = 0; k < 8; k++) {
                                printf(" %6d", __sptr[k]);
                        }
                        printf("\n");
                }
                printf("\n");
        }
        // print DD, 8 vals per row
        const short *__sptr = (short *)(om->twv + nqw*(p7O_NTRANS-1));
        int kk = 0;
        printf("twv[DD]:\n");
        for(int i = 0; i < nqw; i++) {
                for(int j = 0; j < 8; j++) {
                        printf(" %6d", __sptr[kk++]);
                }
                printf("\n");
        }

        printf("rwv:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                printf("rwv[%2d]:", i);

                const short *__sptr = (short *)om->rwv[i];
                for(int j = 0; j < om->M; j++) {
                        printf(" %6d", __sptr[(j%nqw)*8 + (j/nqw)]);
                }
                printf("\n");
        }

        printf("rwv strided:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                printf("rwv[%2d]:", i);

                const short *__sptr = (short *)om->rwv[i];
                for(int j = 0; j < nqw*8; j++) {
                        printf(" %6d", __sptr[j]);
                }
                printf("\n");
        }


        printf("Forward data:\n\n");

        const int nqf = (om->M+3)/4;

        printf("xf:\n");
        for(int i = 0; i < p7O_NXSTATES; i++) {
                for(int j = 0; j < p7O_NXTRANS; j++) {
                        printf(" %12f", om->xf[i][j]);
                }
                printf("\n");
        }

        printf("tfv strided:\n");
        for(int i = 0; i < nqf; i++) {

                printf("tfv[%2d]:\n", i);
                for(int j = 0; j < p7O_NTRANS-1; j++) {

                        const float *__fptr = (float *)(om->tfv + i*(p7O_NTRANS-1) + j);
                        for(int k = 0; k < 4; k++) {
                                printf(" %12f", __fptr[k]);
                        }
                        printf("\n");
                }
                printf("\n");
        }
        // print DD, 4 vals per row
        const float *__fptr = (float *)(om->tfv + nqf*(p7O_NTRANS-1));
        kk = 0;
        printf("tfv[DD]:\n");
        for(int i = 0; i < nqf; i++) {
                for(int j = 0; j < 4; j++) {
                        printf(" %12f", __fptr[kk++]);
                }
                printf("\n");
        }

        printf("rfv:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                printf("rfv[%2d]:", i);

                const float *__fptr = (float *)om->rfv[i];
                for(int j = 0; j < om->M; j++) {
                        printf(" %12f", __fptr[(j%nqf)*4 + (j/nqf)]);
                }
                printf("\n");
        }

        printf("rfv strided:\n");
        for(int i = 0; i < om->abc->Kp; i++) {
                printf("rfv[%2d]:", i);

                const float *__fptr = (float *)om->rfv[i];
                for(int j = 0; j < nqf*4; j++) {
                        printf(" %12f", __fptr[j]);
                }
                printf("\n");
        }

        return;
}
#endif


