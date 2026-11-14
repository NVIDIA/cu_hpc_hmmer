/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * cu_hpc_jackhmmer: iterative search of a protein sequence against a protein database
 *
 * OpenMP/CUDA version by Mauro Bisson (maurob@nvidia.com). The OpenMP
 * parallelization strategy follows the one used for hmmsearch (see
 * cu_hpc_hmmsearch.c).
 */
#include <p7_config.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

#include <malloc.h>

#include <sys/mman.h>
#include <sys/stat.h>

#include "easel.h"
#include "esl_alphabet.h"
#include "esl_dmatrix.h"
#include "esl_getopts.h"
#include "esl_keyhash.h"
#include "esl_msa.h"
#include "esl_msafile.h"
#include "esl_scorematrix.h"
#include "esl_sq.h"
#include "esl_sqio.h"
#include "esl_stopwatch.h"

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

#define INITIAL_SEQLEN_ALLOC_SIZE (360)
#define DYN_LOAD_BAL_MIN_BUF_SIZE (1)
#define INITIAL_DEV_OPROFILE_SIZE ONE_MB

int g_work_counter;
int g_nqconverged;

typedef struct {
        // no checkpointing for now
        //P7_HMM *hmm;
        //P7_HMM **ret_hmm;

        P7_BG *bg;

        P7_OPROFILE *om;
        int *om_M;

        ESL_KEYHASH *kh;
        int *kh_nkeys;

        P7_TRACE *qtr;
        P7_BUILDER *bld;

        int *nnew_targets;

        // we have one per iteration
        // because they are needed
        // to print per-iteration
        // outout
        P7_PIPELINE **pli;
        P7_TOPHITS **th;
        ESL_MSA **msa;

        // to prevent queries that
        // converged before maxit
        // iterations to continue
        int converged;
} qryData_t;

typedef struct {
        // command-line options
        ESL_GETOPTS *go;

        // alphabet of the queries and of the sequences
        ESL_ALPHABET *abc;

        // output streams: main output, alignment of the hits (-A)
        // and the two tabular outputs
        FILE *ofp;
        FILE *afp;
        FILE *tblfp;
        FILE *domtblfp;

        // max width of the text output lines, 0 if unlimited
        int textw;

        // number of OpenMP threads
        int num_threads;

        // max number of iterations (-N)
        int maxit;

        // to make sure to print
        // TabularTargets/Domains
        // header only once
        int tbl_header_done;
        int domtbl_header_done;

        // --chkhmm: one flag per iteration, so that the first
        // query written to <basename>-<i>.hmm truncates it and
        // the remaining ones append (maxit entries)
        int *chkhmm_started;

        // total sequences in the target db, or 0 if not known up front
        // (non-indexable stream). Used to give every work unit the same search
        // space when deciding which hits to create.
        int nseq_db; 
} outputInfo_t;

// "Global" application configuration shared by all threads/processes
//
// This structure is passed to routines within main.c, as a means of semi-encapsulation
// of shared data amongst different parallel processes (threads or MPI processes).
//
typedef struct {
        char *qfile;  /* file to read query sequence from */
        char *dbfile; /* file to read sequence(s) from    */

        int ndev;         /* number of GPUs in use */
        int *devs_pci_id; /* indices of the GPUs before CUDA_VISIBLE_DEVICES resitrction */
        int *devs;        /* indices of the GPUs after  CUDA_VISIBLE_DEVICES resitrction */
} config_t;

#define REPOPTS     "-E,-T,--cut_ga,--cut_nc,--cut_tc"
#define DOMREPOPTS  "--domE,--domT,--cut_ga,--cut_nc,--cut_tc"
#define INCOPTS     "--incE,--incT,--cut_ga,--cut_nc,--cut_tc"
#define INCDOMOPTS  "--incdomE,--incdomT,--cut_ga,--cut_nc,--cut_tc"
#define THRESHOPTS  "-E,-T,--domE,--domT,--incE,--incT,--incdomE,--incdomT,--cut_ga,--cut_nc,--cut_tc"
#define CONOPTS     "--fast,--hand"                                         // jackhmmer doesn't use these - but leave them for consistency
#define EFFOPTS     "--eent,--eentexp,--eclust,--eset,--enone"              // Exclusive options for effective sequence number calculation
#define WGTOPTS     "--wgsc,--wblosum,--wpb,--wnone"                        // Exclusive options for relative weighting

static ESL_OPTIONS options[] = {
  /* name           type              default   env  range   toggles     reqs   incomp                             help                                                  docgroup*/
  { "-h",           eslARG_NONE,        FALSE, NULL, NULL,      NULL,    NULL,  NULL,            "show brief help on version and usage",                         1 },
  { "-N",           eslARG_INT,           "5", NULL, "n>0",     NULL,    NULL,  NULL,            "set maximum number of iterations to <n>",                      1 },
/* Control of output */
  { "-o",           eslARG_OUTFILE,      NULL, NULL, NULL,      NULL,    NULL,  NULL,            "direct output to file <f>, not stdout",                        2 },
  { "-A",           eslARG_OUTFILE,      NULL, NULL, NULL,      NULL,    NULL,  NULL,            "save multiple alignment of hits to file <f>",                  2 },
  { "--tblout",     eslARG_OUTFILE,      NULL, NULL, NULL,      NULL,    NULL,  NULL,            "save parseable table of per-sequence hits to file <f>",        2 },
  { "--domtblout",  eslARG_OUTFILE,      NULL, NULL, NULL,      NULL,    NULL,  NULL,            "save parseable table of per-domain hits to file <f>",          2 },
  { "--chkhmm",     eslARG_OUTFILE,      NULL, NULL, NULL,      NULL,    NULL,  NULL,            "save HMM checkpoints to files <f>-<iteration>.hmm",            2 },
  { "--chkali",     eslARG_OUTFILE,      NULL, NULL, NULL,      NULL,    NULL,  NULL,            "save alignment checkpoints to files <f>-<iteration>.sto",      2 },
  { "--acc",        eslARG_NONE,        FALSE, NULL, NULL,      NULL,    NULL,  NULL,            "prefer accessions over names in output",                       2 },
  { "--noali",      eslARG_NONE,        FALSE, NULL, NULL,      NULL,    NULL,  NULL,            "don't output alignments, so output is smaller",                2 },
  { "--notextw",    eslARG_NONE,         NULL, NULL, NULL,      NULL,    NULL, "--textw",        "unlimit ASCII text output line width",                         2 },
  { "--textw",      eslARG_INT,         "120", NULL, "n>=120",  NULL,    NULL, "--notextw",      "set max width of ASCII text output lines",                     2 },
/* Control of scoring system */
  { "--popen",      eslARG_REAL,       "0.02", NULL, "0<=x<0.5",NULL,    NULL,  NULL,            "gap open probability",                                         3 },
  { "--pextend",    eslARG_REAL,        "0.4", NULL, "0<=x<1",  NULL,    NULL,  NULL,            "gap extend probability",                                       3 },
  { "--mx",         eslARG_STRING, "BLOSUM62", NULL, NULL,      NULL,    NULL,  "--mxfile",      "substitution score matrix choice (of some built-in matrices)", 3 },
  { "--mxfile",     eslARG_INFILE,       NULL, NULL, NULL,      NULL,    NULL,  "--mx",          "read substitution score matrix from file <f>",                 3 },
/* Control of reporting thresholds */
  { "-E",           eslARG_REAL,       "10.0", NULL, "x>0",     NULL,    NULL,  REPOPTS,         "report sequences <= this E-value threshold in output",         4 },
  { "-T",           eslARG_REAL,        FALSE, NULL, NULL,      NULL,    NULL,  REPOPTS,         "report sequences >= this score threshold in output",           4 },
  { "--domE",       eslARG_REAL,       "10.0", NULL, "x>0",     NULL,    NULL,  DOMREPOPTS,      "report domains <= this E-value threshold in output",           4 },
  { "--domT",       eslARG_REAL,        FALSE, NULL, NULL,      NULL,    NULL,  DOMREPOPTS,      "report domains >= this score cutoff in output",                4 },
/* Control of inclusion (significance) thresholds */
  { "--incE",       eslARG_REAL,      "0.001", NULL, "x>0",     NULL,    NULL,  INCOPTS,         "consider sequences <= this E-value threshold as significant",  5 },
  { "--incT",       eslARG_REAL,        FALSE, NULL, NULL,      NULL,    NULL,  INCOPTS,         "consider sequences >= this score threshold as significant",    5 },
  { "--incdomE",    eslARG_REAL,      "0.001", NULL, "x>0",     NULL,    NULL,  INCDOMOPTS,      "consider domains <= this E-value threshold as significant",    5 },
  { "--incdomT",    eslARG_REAL,        FALSE, NULL, NULL,      NULL,    NULL,  INCDOMOPTS,      "consider domains >= this score threshold as significant",      5 },
/* Model-specific thresholding for both reporting and inclusion (unused in jackhmmer, but p7_Builder() needs them set to defaults) */
  { "--cut_ga",     eslARG_NONE,        FALSE, NULL, NULL,      NULL,    NULL,  THRESHOPTS,      "use profile's GA gathering cutoffs to set all thresholding",  99 },  // group=99 undocuments them; process_commandline() prohibits them.
  { "--cut_nc",     eslARG_NONE,        FALSE, NULL, NULL,      NULL,    NULL,  THRESHOPTS,      "use profile's NC noise cutoffs to set all thresholding",      99 },
  { "--cut_tc",     eslARG_NONE,        FALSE, NULL, NULL,      NULL,    NULL,  THRESHOPTS,      "use profile's TC trusted cutoffs to set all thresholding",    99 },
/* Control of acceleration pipeline */
  { "--max",        eslARG_NONE,        FALSE, NULL, NULL,      NULL,    NULL, "--F1,--F2,--F3", "Turn all heuristic filters off (less speed, more power)",      7 },
  { "--F1",         eslARG_REAL,       "0.02", NULL, NULL,      NULL,    NULL, "--max",          "Stage 1 (MSV) threshold: promote hits w/ P <= F1",             7 },
  { "--F2",         eslARG_REAL,       "1e-3", NULL, NULL,      NULL,    NULL, "--max",          "Stage 2 (Vit) threshold: promote hits w/ P <= F2",             7 },
  { "--F3",         eslARG_REAL,       "1e-5", NULL, NULL,      NULL,    NULL, "--max",          "Stage 3 (Fwd) threshold: promote hits w/ P <= F3",             7 },
  { "--nobias",     eslARG_NONE,         NULL, NULL, NULL,      NULL,    NULL, "--max",          "turn off composition bias filter",                             7 },
/* Alternative model construction strategies */
  { "--fast",       eslARG_NONE,        FALSE, NULL, NULL,    CONOPTS,   NULL,  NULL,            "assign cols w/ >= symfrac residues as consensus",              99 }, // unused/prohibited in jackhmmer. Models must be --hand.
  { "--hand",       eslARG_NONE,    "default", NULL, NULL,    CONOPTS,   NULL,  NULL,            "manual construction (requires reference annotation)",          99 },
  { "--symfrac",    eslARG_REAL,        "0.5", NULL, "0<=x<=1", NULL,"--fast",  NULL,            "sets sym fraction controlling --fast construction",            99 },
  { "--fragthresh", eslARG_REAL,        "0.5", NULL, "0<=x<=1", NULL,    NULL,  NULL,            "if L <= x*alen, tag sequence as a fragment",                   8 },
/* Alternative relative sequence weighting strategies */
  { "--wpb",        eslARG_NONE,    "default", NULL, NULL,   WGTOPTS,    NULL,  NULL,            "Henikoff position-based weights",                              9 },
  { "--wgsc",       eslARG_NONE,         NULL, NULL, NULL,   WGTOPTS,    NULL,  NULL,            "Gerstein/Sonnhammer/Chothia tree weights",                     9 },
  { "--wblosum",    eslARG_NONE,         NULL, NULL, NULL,   WGTOPTS,    NULL,  NULL,            "Henikoff simple filter weights",                               9 },
  { "--wnone",      eslARG_NONE,         NULL, NULL, NULL,   WGTOPTS,    NULL,  NULL,            "don't do any relative weighting; set all to 1",                9 },
  { "--wgiven",     eslARG_NONE,         NULL, NULL, NULL,   WGTOPTS,    NULL,  NULL,            "use weights as given in MSA file",                            99 }, /* unused/prohibited in jackhmmer */
  { "--wid",        eslARG_REAL,       "0.62", NULL,"0<=x<=1", NULL,"--wblosum",NULL,            "for --wblosum: set identity cutoff",                           9 },
/* Alternative effective sequence weighting strategies */
  { "--eent",       eslARG_NONE,    "default", NULL, NULL,   EFFOPTS,    NULL,  NULL,            "adjust eff seq # to achieve relative entropy target",          10 },
  { "--eentexp",    eslARG_NONE,     "default",NULL, NULL,    EFFOPTS,    NULL, NULL,            "adjust eff seq # to reach rel. ent. target using exp scaling", 10 },
  { "--eclust",     eslARG_NONE,        FALSE, NULL, NULL,   EFFOPTS,    NULL,  NULL,            "eff seq # is # of single linkage clusters",                    10 },
  { "--enone",      eslARG_NONE,        FALSE, NULL, NULL,   EFFOPTS,    NULL,  NULL,            "no effective seq # weighting: just use nseq",                  10 },
  { "--eset",       eslARG_REAL,         NULL, NULL, NULL,   EFFOPTS,    NULL,  NULL,            "set eff seq # for all models to <x>",                          10 },
  { "--ere",        eslARG_REAL,         NULL, NULL,"x>0",      NULL,    NULL, NULL,            "for --eent[exp]: set minimum rel entropy/position to <x>",      10 },
  { "--esigma",     eslARG_REAL,       "45.0", NULL,"x>0",      NULL,    NULL, NULL,            "for --eent[exp]: set sigma param to <x>",                       10 },
  { "--eid",        eslARG_REAL,       "0.62", NULL,"0<=x<=1",  NULL,"--eclust",NULL,            "for --eclust: set fractional identity cutoff to <x>",          10 },
/* Alternative prior strategies */
  { "--pnone",       eslARG_NONE,       FALSE, NULL, NULL,      NULL,    NULL,"--plaplace",      "don't use any prior; parameters are frequencies",             13 },
  { "--plaplace",    eslARG_NONE,       FALSE, NULL, NULL,      NULL,    NULL,   "--pnone",      "use a Laplace +1 prior",                                      13 },
/* Control of E-value calibration */
  { "--EmL",         eslARG_INT,        "200", NULL,"n>0",      NULL,    NULL,  NULL,            "length of sequences for MSV Gumbel mu fit",                   11 },
  { "--EmN",         eslARG_INT,        "200", NULL,"n>0",      NULL,    NULL,  NULL,            "number of sequences for MSV Gumbel mu fit",                   11 },
  { "--EvL",         eslARG_INT,        "200", NULL,"n>0",      NULL,    NULL,  NULL,            "length of sequences for Viterbi Gumbel mu fit",               11 },
  { "--EvN",         eslARG_INT,        "200", NULL,"n>0",      NULL,    NULL,  NULL,            "number of sequences for Viterbi Gumbel mu fit",               11 },
  { "--EfL",         eslARG_INT,        "100", NULL,"n>0",      NULL,    NULL,  NULL,            "length of sequences for Forward exp tail tau fit",            11 },
  { "--EfN",         eslARG_INT,        "200", NULL,"n>0",      NULL,    NULL,  NULL,            "number of sequences for Forward exp tail tau fit",            11 },
  { "--Eft",         eslARG_REAL,      "0.04", NULL,"0<x<1",    NULL,    NULL,  NULL,            "tail mass for Forward exponential tail tau fit",              11 },
/* Other options */
  { "--nonull2",    eslARG_NONE,         NULL, NULL, NULL,      NULL,    NULL,  NULL,            "turn off biased composition score corrections",               12 },
  { "-Z",           eslARG_REAL,        FALSE, NULL, "x>0",     NULL,    NULL,  NULL,            "set # of comparisons done, for E-value calculation",          12 },
  { "--domZ",       eslARG_REAL,        FALSE, NULL, "x>0",     NULL,    NULL,  NULL,            "set # of significant seqs, for domain E-value calculation",   12 },
  { "--seed",       eslARG_INT,          "42", NULL, "n>=0",    NULL,    NULL,  NULL,            "set RNG seed to <n> (if 0: one-time arbitrary seed)",         12 },
  { "--qformat",    eslARG_STRING,       NULL, NULL, NULL,      NULL,    NULL,  NULL,            "assert query <seqfile> is in format <s>: no autodetection",   12 },
  { "--tformat",    eslARG_STRING,       NULL, NULL, NULL,      NULL,    NULL,  NULL,            "assert target <seqdb> is in format <s>>: no autodetection",   12 },

  // buffer sizes and thread count
  { "--seq_buffer", eslARG_INT, "200000",              NULL, "n>=1", NULL, NULL, NULL, "# database sequences buffer",   14 },
  { "--qry_buffer", eslARG_INT,    "500",              NULL, "n>=1", NULL, NULL, NULL, "# query sequences per buffer",  14 },
  { "--cpu",        eslARG_INT,      "1", "OMP_NUM_THREADS", "n>=1", NULL, NULL, NULL, "number of OpenMP threads",      14 },

  /* GPU options */
  /*      name        type  default   env  range  toggles   reqs   incomp                                            help  docgroup */
  {       "--gpu",    eslARG_INT,       "0", NULL,  NULL,    NULL,  NULL,    NULL,                        "First GPU to use",       15 },
  {      "--ngpu",    eslARG_INT,       "1", NULL,  NULL,    NULL,  NULL,    NULL,                   "Number of GPUs to use",       15 },
  {   "--nstream",    eslARG_INT,       "6", NULL,  NULL,    NULL,  NULL,    NULL,         "Number of stream per GPU to use",       15 },
  {   "--sortseq",   eslARG_NONE,      NULL, NULL,  NULL,    NULL,  NULL,    NULL,            "Toggle sequence buffers sort",       15 },
  {  "--gpu-list", eslARG_STRING,      NULL, NULL,  NULL,    NULL,  NULL,    NULL,            "Explicit list of GPUs to use",       15 },
  {          "-v",   eslARG_NONE,      NULL, NULL,  NULL,    NULL,  NULL,    NULL,                   "Toggle verbose output",       14 },

 {  0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
};

static char usage[]  = "[-options] <seqfile> <seqdb>";
static char banner[] = "iteratively search a protein sequence against a protein database";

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
 * Parse argv into a fresh ESL_GETOPTS and return the query-file and sequence-DB
 * file names. Handles -h/usage and exits on a parse error.
 */
static int  process_commandline(int argc, char **argv, ESL_GETOPTS **ret_go,
                                char **ret_qfile, char **ret_dbfile);

/* output_header()
 * Print the run banner (version, options in effect, query/target files) to <ofp>.
 */
static int  output_header(FILE *ofp, ESL_GETOPTS *go, char *qfile, char *dbfile);

/* ---- input buffers ---- */

/* get_seq_buffer()
 * Read the next batch of up to <seq_buffer_len> DB sequences (readSeqStream),
 * optionally sort them longest-first when <sortseq> is set, and pack them into the
 * pinned CUDA sequence buffer <cuseqs>; <*nread> gets the count. Returns eslOK while
 * sequences remain, eslEOF at end of file.
 */
static int  get_seq_buffer(int sortseq, seqStream_t *stream, int seq_buffer_len,
                           int *nread, ESL_SQ **seqs, cudaSeqData_t *cuseqs);

/* get_qry_buffer()
 * Read the next batch of up to <qry_buffer_len> query sequences (readSeqStream)
 * into <qseqs>; <*nread> gets the count. Returns eslOK while queries remain, eslEOF
 * at end of file.
 */
static int  get_qry_buffer(seqStream_t *stream, int qry_buffer_len,
                           int *nread, ESL_SQ **qseqs);

/* ---- query lifecycle ---- */

/* query_init()
 * One-time setup of a qryData_t before a query runs: allocate the per-iteration
 * arrays (up to <maxit> rounds), create the p7_builder and its score system, and
 * the keyhash used to detect convergence.
 */
static void query_init(int maxit, outputInfo_t *outinfo, P7_BG *bg, qryData_t *query);

/* get_query_data()
 * Build the search model for iteration <it>: round 0 from the query sequence alone
 * (p7_SingleBuilder), later rounds from the previous round's MSA (p7_Builder). Sets
 * up the round's pipeline/tophits, optionally checkpoints the HMM, and loads the
 * optimized profile into <cuOP_h> for the GPU.
 */
static void get_query_data(int it, ESL_SQ *qsq, qryData_t *qry, oprofile_t *cuOP_h,
                           ESL_GETOPTS *go, outputInfo_t *outinfo);

/* check_converged()
 * After iteration <it>, threshold and rank its hits, build the round's MSA (adding
 * the query), and set qry->converged when no new targets appear and the alignment
 * stopped growing.
 */
static int  check_converged(int it, ESL_SQ *qsq, qryData_t *qry, outputInfo_t *outinfo);

/* reset_query()
 * Free/clear one qryData_t's per-iteration state (up to <maxit> rounds: pipelines,
 * tophits, MSAs, profile, trace, bg, keyhash) so the slot can be reused for the
 * next query.
 */
static void reset_query(int maxit, qryData_t *qry);

/* reset_qry_buffer()
 * Call reset_query() on each of the <nqry> qryData_t slots in <qdata> to ready the
 * whole query buffer for reuse.
 */
static void reset_qry_buffer(int nqry, qryData_t **qdata, outputInfo_t *outinfo);

/* checkpoint_hmm()
 * Write <hmm> to the per-iteration checkpoint file "<basename>-<iteration>.hmm"
 * (enabled by --chkhmm).
 */
static void checkpoint_hmm(P7_HMM *hmm, char *basename, int iteration, int *started);

/* ---- compute ---- */

/* proc_buffers()
 * Dispatch one (<nseq> DB sequences) x (<nqry> queries) tile for iteration <it>:
 * fan the queries out over the NUMA-aware slot pool as OpenMP tasks, each running
 * process_seqs() on a GPU slot.
 */
static void proc_buffers(int it, int nseq, ESL_SQ **seqs, cudaSeqData_t *cuseqs,
                         int nqry, qryData_t **qdata, cudaHmmData_t *cuhmms,
                         slotPool_t *pool, outputInfo_t *outinfo);

/* process_seqs()
 * GPU worker for iteration <it>: run the filter pipeline for all <nseq> DB
 * sequences in <cuseqs> against one query's profile <cuOP_h>/<qry> on the device held
 * by slot <sinfo>, then pass the survivors to finishSeqCpu().
 */
static int  process_seqs(int it, slotInfo_t *sinfo, cudaSeqData_t *cuseqs, oprofile_t *cuOP_h,
                         qryData_t *qry, int nseq, ESL_SQ **seqs, outputInfo_t *outinfo);

/* finishSeqCpu()
 * For the DB sequences that passed the GPU filters at iteration <it> (compacted
 * into <seqs_compact> with their GPU scores/matrices), run the CPU pipeline tail
 * (p7_PipelineTail) and merge the hits into the query's round-<it> tophits.
 */
static int  finishSeqCpu(int it, int nseq, ESL_SQ **seqs_compact, float *fwdPassScr,
                         unsigned char *bckHasOwnScale, long long *xmxOff,
                         float *fwdXmxBuf, float *bckXmxBuf,
                         qryData_t *qry, outputInfo_t *outinfo);

/* ---- output ---- */
/* output_query()
 * Write one finished query's results -- its per-round summary and the reportable
 * target/domain hits -- to the human-readable (<ofp>), alignment (<afp>) and
 * tabular (<tblfp>/<domtblfp>) streams, printing table headers as requested.
 */
static void output_query(ESL_SQ *qsq, qryData_t *qry, FILE *ofp, FILE *afp,
                         FILE *tblfp, FILE *domtblfp,
                         int tbl_header, int domtbl_header, outputInfo_t *outinfo);
/* write_qry_buffer()
 * Write a whole batch of <nqry> queries' results in order via output_query(),
 * arranging that each table header is emitted exactly once across the batch, and
 * clear each query's converged flag.
 */
static void write_qry_buffer(int nqry, ESL_SQ **qseqs, qryData_t **qdata, outputInfo_t *outinfo);

/* ---- orchestrator ---- */

/* omp_master()
 * Top-level orchestrator (one OpenMP master thread): open the query and DB streams,
 * build the slot pool and buffers, drive the iterative search of each query buffer
 * against the DB (query_init/get_query_data -> proc_buffers -> check_converged,
 * looping until convergence or maxit) and the final output. Called from main().
 */
static int  omp_master(ESL_GETOPTS *go, config_t *cfg);


/* process_commandline()
 * Take argc, argv, and options; parse the command line;
 * display help/usage info.
 */
static int
process_commandline(int argc, char **argv, ESL_GETOPTS **ret_go, char **ret_qfile, char **ret_dbfile) {

  ESL_GETOPTS *go = esl_getopts_Create(options);
  int          status;

  if (esl_opt_ProcessEnvironment(go)         != eslOK)  { if (printf("Failed to process environment: %s\n", go->errbuf) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_ProcessCmdline(go, argc, argv) != eslOK)  { if (printf("Failed to parse command line: %s\n",  go->errbuf) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_VerifyConfig(go)               != eslOK)  { if (printf("Failed to parse command line: %s\n",  go->errbuf) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }

  /* jackhmmer prohibits setting some standard p7_Builder() options.
   * they don't appear in documentation (they're set to help group 99)
   * but we want to make positively sure they don't get set. Not
   * sufficient to do ! esl_opt_IsDefault(), which only checks that
   * the setting is at default regardless of how it was set that way;
   * instead, verify that the option wasn't set at all.
   */
  if (esl_opt_GetSetter(go, "--cut_ga")  != eslARG_SETBY_DEFAULT)  { if (printf("Failed to parse command line: jackhmmer does not accept a --cut-ga option\n")  < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_GetSetter(go, "--cut_nc")  != eslARG_SETBY_DEFAULT)  { if (printf("Failed to parse command line: jackhmmer does not accept a --cut-nc option\n")  < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_GetSetter(go, "--cut_tc")  != eslARG_SETBY_DEFAULT)  { if (printf("Failed to parse command line: jackhmmer does not accept a --cut-tc option\n")  < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_GetSetter(go, "--fast")    != eslARG_SETBY_DEFAULT)  { if (printf("Failed to parse command line: jackhmmer does not accept a --fast option\n")    < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_GetSetter(go, "--hand")    != eslARG_SETBY_DEFAULT)  { if (printf("Failed to parse command line: jackhmmer does not accept a --hand option\n")    < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_GetSetter(go, "--symfrac") != eslARG_SETBY_DEFAULT)  { if (printf("Failed to parse command line: jackhmmer does not accept a --symfrac option\n") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if (esl_opt_GetSetter(go, "--wgiven")  != eslARG_SETBY_DEFAULT)  { if (printf("Failed to parse command line: jackhmmer does not accept a --wgiven option\n")  < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }

  /* help format: */
  if (esl_opt_GetBoolean(go, "-h") == TRUE)
    {
      p7_banner(stdout, argv[0], banner);
      esl_usage(stdout, argv[0], usage);
      if (puts("\nBasic options:")                                                            < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 1, 2, 80); /* 1= group; 2 = indentation; 120=textwidth*/

      if (puts("\nOptions directing output:")                                                 < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 2, 2, 80);

      if (puts("\nOptions controlling scoring system in first iteration:")                    < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 3, 2, 80);

      if (puts("\nOptions controlling reporting thresholds:")                                 < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 4, 2, 80);

      if (puts("\nOptions controlling significance thresholds for inclusion in next round:")  < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 5, 2, 80);

      if (puts("\nOptions controlling acceleration heuristics:")                              < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 7, 2, 80);

      if (puts("\nOptions controlling model construction after first iteration:")             < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 8, 2, 80);

      if (puts("\nOptions controlling relative weights in models after first iteration:")     < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 9, 2, 80);

      if (puts("\nOptions controlling effective seq number in models after first iteration:") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 10, 2, 80);

      if (puts("\nOptions controlling prior strategy in models after first iteration:")       < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 13, 2, 80);

      if (puts("\nOptions controlling E value calibration:")                                  < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 11, 2, 80);

      if (puts("\nOther expert options:")                                                     < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 12, 2, 80);

      if (puts("\nInput buffering and threading options:")                                     < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 14, 2, 80);

      if (puts("\nGPU control:")                                                              < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
      esl_opt_DisplayHelp(stdout, go, 15, 2, 80);
      exit(0);
    }

  if (esl_opt_ArgNumber(go)                 != 2)    { if (puts("Incorrect number of command line arguments.")      < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");      goto FAILURE; }
  if ((*ret_qfile  = esl_opt_GetArg(go, 1)) == NULL) { if (puts("Failed to get <seqfile> argument on command line") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }
  if ((*ret_dbfile = esl_opt_GetArg(go, 2)) == NULL) { if (puts("Failed to get <seqdb> argument on command line")   < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");   goto FAILURE; }

  /* Validate any attempted use of stdin streams */
  if (strcmp(*ret_dbfile, "-") == 0)
    { if (puts("jackhmmer cannot read <seqdb> from stdin stream") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed"); goto FAILURE; }

  *ret_go = go;
  return eslOK;

 FAILURE:  /* all errors handled here are user errors, so be polite.  */
  esl_usage(stdout, argv[0], usage);
  if (puts("\nwhere basic options are:") < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
  esl_opt_DisplayHelp(stdout, go, 1, 2, 120); /* 1= group; 2 = indentation; 120=textwidth*/
  if (printf("\nTo see more help on available options, do %s -h\n\n", argv[0]) < 0) ESL_XEXCEPTION_SYS(eslEWRITE, "write failed");
  esl_getopts_Destroy(go);
  exit(1);

 ERROR:
  if (go) esl_getopts_Destroy(go);
  exit(status);
}

static int
output_header(FILE *ofp, ESL_GETOPTS *go, char *qfile, char *dbfile) {

  p7_banner(ofp, go->argv[0], banner);

  if (fprintf(ofp, "# query sequence file:             %s\n", qfile)                                                                                  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (fprintf(ofp, "# target sequence database:        %s\n", dbfile)                                                                                 < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-N")           && fprintf(ofp, "# maximum iterations set to:       %d\n",             esl_opt_GetInteger(go, "-N"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-o")           && fprintf(ofp, "# output directed to file:         %s\n",             esl_opt_GetString(go, "-o"))          < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-A")           && fprintf(ofp, "# MSA of hits saved to file:       %s\n",             esl_opt_GetString(go, "-A"))          < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--tblout")     && fprintf(ofp, "# per-seq hits tabular output:     %s\n",             esl_opt_GetString(go, "--tblout"))    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domtblout")  && fprintf(ofp, "# per-dom hits tabular output:     %s\n",             esl_opt_GetString(go, "--domtblout")) < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--chkhmm")     && fprintf(ofp, "# HMM checkpoint files output:     %s-<i>.hmm\n",     esl_opt_GetString(go, "--chkhmm"))    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--chkali")     && fprintf(ofp, "# MSA checkpoint files output:     %s-<i>.sto\n",     esl_opt_GetString(go, "--chkali"))    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--acc")        && fprintf(ofp, "# prefer accessions over names:    yes\n")                                                  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--noali")      && fprintf(ofp, "# show alignments in output:       no\n")                                                   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--notextw")    && fprintf(ofp, "# max ASCII text line length:      unlimited\n")                                            < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--textw")      && fprintf(ofp, "# max ASCII text line length:      %d\n",             esl_opt_GetInteger(go, "--textw"))    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--popen")      && fprintf(ofp, "# gap open probability:            %f\n",             esl_opt_GetReal   (go, "--popen"))    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--pextend")    && fprintf(ofp, "# gap extend probability:          %f\n",             esl_opt_GetReal   (go, "--pextend"))  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--mx")         && fprintf(ofp, "# subst score matrix (built-in):   %s\n",             esl_opt_GetString (go, "--mx"))       < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--mxfile")     && fprintf(ofp, "# subst score matrix (file):       %s\n",             esl_opt_GetString (go, "--mxfile"))   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-E")           && fprintf(ofp, "# sequence reporting threshold:    E-value <= %g\n",  esl_opt_GetReal   (go, "-E"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-T")           && fprintf(ofp, "# sequence reporting threshold:    score <= %g\n",    esl_opt_GetReal   (go, "-T"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domE")       && fprintf(ofp, "# domain reporting threshold:      E-value <= %g\n",  esl_opt_GetReal   (go, "--domE"))     < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domT")       && fprintf(ofp, "# domain reporting threshold:      score <= %g\n",    esl_opt_GetReal   (go, "--domT"))     < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incE")       && fprintf(ofp, "# sequence inclusion threshold:    E-value <= %g\n",  esl_opt_GetReal   (go, "--incE"))     < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incT")       && fprintf(ofp, "# sequence inclusion threshold:    score >= %g\n",    esl_opt_GetReal   (go, "--incT"))     < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incdomE")    && fprintf(ofp, "# domain inclusion threshold:      E-value <= %g\n",  esl_opt_GetReal   (go, "--incdomE"))  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--incdomT")    && fprintf(ofp, "# domain inclusion threshold:      score >= %g\n",    esl_opt_GetReal   (go, "--incdomT"))  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
//if (esl_opt_IsUsed(go, "--cut_ga")     && fprintf(ofp, "# model-specific thresholding:     GA cutoffs\n")                                           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
//if (esl_opt_IsUsed(go, "--cut_nc")     && fprintf(ofp, "# model-specific thresholding:     NC cutoffs\n")                                           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
//if (esl_opt_IsUsed(go, "--cut_tc")     && fprintf(ofp, "# model-specific thresholding:     TC cutoffs\n")                                           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--max")        && fprintf(ofp, "# Max sensitivity mode:            on [all heuristic filters off]\n")                       < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--F1")         && fprintf(ofp, "# MSV filter P threshold:       <= %g\n",             esl_opt_GetReal(go, "--F1"))          < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--F2")         && fprintf(ofp, "# Vit filter P threshold:       <= %g\n",             esl_opt_GetReal(go, "--F2"))          < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--F3")         && fprintf(ofp, "# Fwd filter P threshold:       <= %g\n",             esl_opt_GetReal(go, "--F3"))          < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--nobias")     && fprintf(ofp, "# biased composition HMM filter:   off\n")                                                  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--fast")       && fprintf(ofp, "# model architecture construction: fast/heuristic\n")                                       < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--hand")       && fprintf(ofp, "# model architecture construction: hand-specified by RF annotation\n")                      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--symfrac")    && fprintf(ofp, "# sym frac for model structure:    %.3f\n",           esl_opt_GetReal(go, "--symfrac"))     < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--fragthresh") && fprintf(ofp, "# define fragments if <= x*alen:   %.3f\n",           esl_opt_GetReal(go, "--fragthresh"))  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--wpb")        && fprintf(ofp, "# relative weighting scheme:       Henikoff PB\n")                                          < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--wgsc")       && fprintf(ofp, "# relative weighting scheme:       G/S/C\n")                                                < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--wblosum")    && fprintf(ofp, "# relative weighting scheme:       BLOSUM filter\n")                                        < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--wnone")      && fprintf(ofp, "# relative weighting scheme:       none\n")                                                 < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--wid")        && fprintf(ofp, "# frac id cutoff for BLOSUM wgts:  %f\n",             esl_opt_GetReal(go, "--wid"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--eent")       && fprintf(ofp, "# effective seq number scheme:     entropy weighting\n")                                    < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--eclust")     && fprintf(ofp, "# effective seq number scheme:     single linkage clusters\n")                              < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--enone")      && fprintf(ofp, "# effective seq number scheme:     none\n")                                                 < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--eset")       && fprintf(ofp, "# effective seq number:            set to %f\n",      esl_opt_GetReal(go, "--eset"))        < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--ere")        && fprintf(ofp, "# minimum rel entropy target:      %f bits\n",        esl_opt_GetReal(go, "--ere"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--esigma")     && fprintf(ofp, "# entropy target sigma parameter:  %f bits\n",        esl_opt_GetReal(go, "--esigma"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--eid")        && fprintf(ofp, "# frac id cutoff for --eclust:     %f\n",             esl_opt_GetReal(go, "--eid"))         < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--pnone")      && fprintf(ofp, "# prior scheme:                    none\n")                                                 < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--plaplace")   && fprintf(ofp, "# prior scheme:                    Laplace +1\n")                                           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--EmL")        && fprintf(ofp, "# seq length, MSV Gumbel mu fit:   %d\n",             esl_opt_GetInteger(go, "--EmL"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--EmN")        && fprintf(ofp, "# seq number, MSV Gumbel mu fit:   %d\n",             esl_opt_GetInteger(go, "--EmN"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--EvL")        && fprintf(ofp, "# seq length, Vit Gumbel mu fit:   %d\n",             esl_opt_GetInteger(go, "--EvL"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--EvN")        && fprintf(ofp, "# seq number, Vit Gumbel mu fit:   %d\n",             esl_opt_GetInteger(go, "--EvN"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--EfL")        && fprintf(ofp, "# seq length, Fwd exp tau fit:     %d\n",             esl_opt_GetInteger(go, "--EfL"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--EfN")        && fprintf(ofp, "# seq number, Fwd exp tau fit:     %d\n",             esl_opt_GetInteger(go, "--EfN"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--Eft")        && fprintf(ofp, "# tail mass for Fwd exp tau fit:   %f\n",             esl_opt_GetReal   (go, "--Eft"))      < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--nonull2")    && fprintf(ofp, "# null2 bias corrections:          off\n")                                                  < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "-Z")           && fprintf(ofp, "# sequence search space set to:    %.0f\n",           esl_opt_GetReal(go, "-Z"))            < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--domZ")       && fprintf(ofp, "# domain search space set to:      %.0f\n",           esl_opt_GetReal(go, "--domZ"))        < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--seed"))
    {
      if (esl_opt_GetInteger(go, "--seed") == 0  && fprintf(ofp, "# random number seed:              one-time arbitrary\n")                           < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
      else if                                      (fprintf(ofp, "# random number seed set to:       %d\n",       esl_opt_GetInteger(go, "--seed"))   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
    }
  if (esl_opt_IsUsed(go, "--qformat")    && fprintf(ofp, "# query <seqfile> format asserted: %s\n",             esl_opt_GetString(go, "--qformat"))   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--tformat")    && fprintf(ofp, "# target <seqdb> format asserted:  %s\n",             esl_opt_GetString(go, "--tformat"))   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");

  if (esl_opt_IsUsed(go, "--cpu")        && fprintf(ofp, "# number of worker threads: %d\n",      esl_opt_GetInteger(go, "--cpu"))        < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--seq_buffer") && fprintf(ofp, "# database sequences buffer:  <= %d\n", esl_opt_GetInteger(go, "--seq_buffer")) < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  if (esl_opt_IsUsed(go, "--qry_buffer") && fprintf(ofp, "# query sequences per buffer: <= %d\n", esl_opt_GetInteger(go, "--qry_buffer")) < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");

  if (fprintf(ofp, "# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -\n\n")                                                   < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
  return eslOK;
}

static int get_seq_buffer(int sortseq,
                          seqStream_t *stream,
                          int seq_buffer_len,
                          int *nread,
                          ESL_SQ **seqs,
                          cudaSeqData_t *cuseqs) {

        long long totlen = 0;

        int sstatus = readSeqStream(stream, seq_buffer_len, seqs, nread, &totlen);
        //printf("[%d], %s: read %d sequences, total length: %lld\n", omp_get_thread_num(), __func__, *nread, totlen);

        if (sortseq) {
                sortSeq(SORT_DESC, nread[0], seqs);
        }
        seq_buffer_concat(nread[0], totlen, seqs, cuseqs);

        return sstatus;
}

static int get_qry_buffer(seqStream_t *stream,
                          int qry_buffer_len,
                          int *nread,
                          ESL_SQ **qseqs) {
        *nread = 0;

        // queries are read from a fasta file, so we
        // use the same functions to read sequences.

        long long totlen; // unused
        int qstatus = readSeqStream(stream, qry_buffer_len, qseqs, nread, &totlen);

        return qstatus;
}

static void query_init(int maxit, outputInfo_t *outinfo, P7_BG *bg, qryData_t *query) {

        int status;

        ESL_GETOPTS *go = outinfo->go;

        query->om = NULL;

        ESL_ALLOC(query->om_M, sizeof(*query->om_M)*maxit);
        ESL_ALLOC(query->th, sizeof(*query->th)*maxit);
        ESL_ALLOC(query->pli, sizeof(*query->pli)*maxit);
        ESL_ALLOC(query->msa, sizeof(*query->msa)*maxit);
        ESL_ALLOC(query->nnew_targets, sizeof(*query->nnew_targets)*maxit);

        memset(query->om_M, 0, sizeof(*query->om_M)*maxit);
        memset(query->th, 0, sizeof(*query->th) *maxit);
        memset(query->pli, 0, sizeof(*query->pli)*maxit);
        memset(query->msa, 0, sizeof(*query->msa)*maxit);
        memset(query->nnew_targets, 0, sizeof(*query->nnew_targets)*maxit);


        query->qtr = NULL;
        query->bg = NULL; //p7_bg_Clone(bg);
        query->converged = 0;
        query->bld = p7_builder_Create(go, outinfo->abc);
        if (esl_opt_IsOn(go, "--mxfile")) {
                status = p7_builder_SetScoreSystem(query->bld,
                                                   esl_opt_GetString(go, "--mxfile"),
                                                   NULL,
                                                   esl_opt_GetReal(go, "--popen"),
                                                   esl_opt_GetReal(go, "--pextend"),
                                                   bg);
        } else {
                status = p7_builder_LoadScoreSystem(query->bld,
                                                    esl_opt_GetString(go, "--mx"),
                                                    esl_opt_GetReal(go, "--popen"),
                                                    esl_opt_GetReal(go, "--pextend"),
                                                    bg);
        }
        if (status != eslOK) {
                p7_Fail("Failed to set single query seq score system:\n%s\n", query->bld->errbuf);
        }

        query->kh = esl_keyhash_Create();
        ESL_ALLOC(query->kh_nkeys, sizeof(*query->kh_nkeys)*maxit);
        memset(query->kh_nkeys, 0, sizeof(*query->kh_nkeys)*maxit);
        return;

ERROR: // required by ESL_ALLOC

        p7_Fail(":%s:%d: allocation failure\n", __func__, __LINE__);
        return;
}

static void get_query_data(int it,
                           ESL_SQ *qsq,
                           qryData_t *qry,
                           oprofile_t *cuOP_h,
                           ESL_GETOPTS *go,
                           outputInfo_t *outinfo) {

        PUSH_RANGE(__func__, NVTX_PURPLE);

        if (qry->bg == NULL) {
                qry->bg = p7_bg_Create(outinfo->abc);
        }

        if (qry->om) {
                p7_oprofile_Destroy(qry->om);
        }

        P7_HMM          *hmm     = NULL;       /* HMM - only needed if checkpointed        */
        P7_HMM         **ret_hmm = NULL;       /* HMM - only needed if checkpointed        */
        if (esl_opt_IsOn(go, "--chkhmm")) ret_hmm = &hmm;

        /* Create the search model: from query alone (round 1) or from MSA (round 2+) */
        if (it == 0)        { /* round 1 */
                int status = p7_SingleBuilder(qry->bld,
                                              qsq,
                                              qry->bg,
                                              // /*ret_hmm*/NULL,
                                              ret_hmm,
                                              &qry->qtr,
                                              NULL,
                                              &qry->om); /* bypass HMM - only need model */
                if (status != eslOK) {
                          p7_Fail("Failed to build model from query %s (round 1):\n%s\n",
                                  qsq->name, qry->bld->errbuf);
                }
        } else {
                /* Throw away old model. Build new one. */
                int status = p7_Builder(qry->bld,
                                        qry->msa[it-1],
                                        qry->bg,
                                        ///*ret_hmm*/NULL,
                                        ret_hmm,
                                        NULL,
                                        NULL,
                                        &qry->om,
                                        NULL);

                if      (status == eslENORESULT) p7_Fail("Failed to construct new model from iteration %d results:\n%s", it, qry->bld->errbuf);
                else if (status == eslEFORMAT)   p7_Fail("Failed to construct new model from iteration %d results:\n%s", it, qry->bld->errbuf);
                else if (status != eslOK)        p7_Fail("Unexpected error constructing new model at iteration %d:",     it);
        }

        if (esl_opt_IsOn(go, "--chkhmm")) {
                // we are inside a taskloop over the queries: serialize the write
                // so concurrent queries don't interleave inside a record. Named
                // so it doesn't serialize against the other critical sections.
                #pragma omp critical (chkhmm)
                checkpoint_hmm(hmm, esl_opt_GetString(go, "--chkhmm"), it+1, outinfo->chkhmm_started + it);

                p7_hmm_Destroy(hmm);
                hmm = NULL;
        }

        // for output at the end of the processing
        qry->om_M[it] = qry->om->M;

        qry->th[it] = p7_tophits_Create();
        qry->pli[it] = p7_pipeline_Create(go, qry->om->M, 400, FALSE, p7_SEARCH_SEQS); /* 400 is a dummy length for now */
        p7_pli_NewModel(qry->pli[it], qry->om, qry->bg);

        // load optimized profile suitable for the GPU
        optProfileGetHost_from_p7Opt(qry->om, cuOP_h);

        POP_RANGE;

        return;
}

static int check_converged(int it,
                           ESL_SQ *qsq,
                           qryData_t *qry,
                           outputInfo_t *outinfo) {

        P7_TOPHITS   *th = qry->th[it];
        P7_PIPELINE *pli = qry->pli[it];
        P7_TRACE    *qtr = qry->qtr;
        ESL_KEYHASH  *kh = qry->kh;

        ESL_ALPHABET  *abc = outinfo->abc;

        p7_tophits_SortBySortkey(th);
        p7_tophits_Threshold(th, pli);

        p7_tophits_CompareRanking(th, kh, &qry->nnew_targets[it]);
        qry->kh_nkeys[it] = kh->nkeys;
/*
        // Moved into write_qry_buffer() to properly
        // align they output with the rest of the program
        p7_tophits_Targets(ofp, th, pli, textw); if (fprintf(ofp, "\n\n") < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
        p7_tophits_Domains(ofp, th, pli, textw); if (fprintf(ofp, "\n\n") < 0) ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
*/
        /* Create alignment of the top hits */
        /* <&qsq, &qtr, 1> included in p7_tophits_Alignment args here => initial query is added to the msa at each round. */
        p7_tophits_Alignment(th, abc, &qsq, &qtr, 1, p7_ALL_CONSENSUS_COLS, &qry->msa[it]);

        esl_msa_Digitize(abc, qry->msa[it], NULL);
        esl_msa_FormatName(qry->msa[it], "%s-i%d", qsq->name, it+1);
        if (qsq->acc[0]  != '\0') esl_msa_SetAccession(qry->msa[it], qsq->acc,  -1);
        if (qsq->desc[0] != '\0') esl_msa_SetDesc     (qry->msa[it], qsq->desc, -1);
        esl_msa_FormatAuthor(qry->msa[it], "jackhmmer (HMMER %s)", HMMER_VERSION);

        int prv_msa_nseq = it == 0 ? 1 : qry->msa[it-1]->nseq;

        if (qry->nnew_targets[it] == 0 && qry->msa[it]->nseq <= prv_msa_nseq) {
                qry->converged = 1;

                #pragma omp atomic update relaxed
                g_nqconverged++;
        }
        // qry->converged is reset in write_qry_buffer()

        return eslOK;
}

static void reset_query(int maxit, qryData_t *qry) {

        if (maxit < 0 || !qry) {
                return;
        }

        for(int it = 0; it < maxit; it++) {

                p7_pipeline_Destroy(qry->pli[it]);
                p7_tophits_Destroy(qry->th[it]);
                esl_msa_Destroy(qry->msa[it]);

                qry->pli[it] = NULL;
                qry->th[it] = NULL;
                qry->msa[it] = NULL;

                qry->om_M[it] = 0;
                qry->kh_nkeys[it] = 0;
                qry->nnew_targets[it] = -1;
        }

        p7_oprofile_Destroy(qry->om);
        p7_trace_Destroy(qry->qtr);
        p7_bg_Destroy(qry->bg);
        qry->om = NULL;
        qry->qtr = NULL;
        qry->bg = NULL;

        esl_keyhash_Reuse(qry->kh);

        qry->converged = 0;

        return;
}

static void reset_qry_buffer(int nqry,
                             qryData_t **qdata,
                             outputInfo_t *outinfo) {

        PUSH_RANGE(__func__, NVTX_WHITE);

        int maxit = outinfo->maxit;

        for(int i = 0; i < nqry; i++) {
                reset_query(maxit, qdata[i]);
        }

        POP_RANGE;
        return;
}

/* checkpoint_hmm()
 *
 * Purpose:   Save <hmm> to a file <basename>-<iteration>.hmm.
 *            The first query written to a given file truncates it and the
 *            rest append; <*started> carries that state across calls (it is
 *            the serial <nquery == 1> test of the original jackhmmer, which
 *            doesn't apply here because queries are not processed in order).
 *
 *            Callers run inside an OpenMP taskloop, so this must be invoked
 *            under the "chkhmm" critical section: without it, concurrent
 *            queries interleave inside a record and the file won't parse.
 *
 *            Note that the critical section only keeps whole records intact,
 *            it does not order them: models are written in taskloop completion
 *            order, so the file holds the same set of models as the original
 *            jackhmmer but in an order that varies from run to run. Anything
 *            reading these files must treat them as an unordered collection
 *            (hmmfetch/hmmpress/hmmstat do); a byte-wise diff of two runs, or
 *            against the original jackhmmer, will not match.
 */
static void checkpoint_hmm(P7_HMM *hmm, char *basename, int iteration, int *started)
{
        FILE *fp         = NULL;
        char *filename   = NULL;

        esl_sprintf(&filename, "%s-%d.hmm", basename, iteration);
        fp = Fopen(filename, started[0] ? "a" : "w");

        started[0] = 1;

        p7_hmmfile_WriteASCII(fp, -1, hmm);

        fclose(fp);
        free(filename);
        return;
}

static void proc_buffers(int it,
                         int nseq,
                         ESL_SQ **seqs,
                         cudaSeqData_t *cuseqs,
                         int nqry,
                         qryData_t **qdata,
                         cudaHmmData_t *cuhmms,
                         slotPool_t *pool,
                         outputInfo_t *outinfo) {

        // global counter
        g_work_counter = 0;

        const int nslot = pool->total_slots;

        //printf("[%d], %s: launching taskloop, nslot: %d, nqry: %d\n", omp_get_thread_num(), __func__, nslot, nqry);
        //printf("\t%s:%d: processing %d sequences and %d queries\n", __func__, __LINE__, nseq, nqry);

        int qry_x_slot = DIV_UP(nqry, nslot);
        int qry_counter = 0;

        for (int node = 0; node < pool->numa_nodes; node++) {

                int node_slots = pool->fifo[node].size;

                // pointer to memory that physically resides on this node
                // (set_numa_bind() was used to allocate it in slotPoolCreate)
                const unsigned char *node_memory = pool->node_mem_ptr[node];

                //verify_allocation_locality(node_memory, node, "node_memory");

                // create a task with qry_x_slot qry-s for each slot on this node
                for (int i = 0; i < node_slots; i++) {

                        int beg_idx = qry_counter;
                        int end_idx = MIN(beg_idx+qry_x_slot, nqry);

                        if (beg_idx >= nqry) break; // No more work to assign

                        //printf("[%d], %s: submitting task on node: %d, nqry: %d\n", omp_get_thread_num(), __func__, node, end_idx-beg_idx);

                        // this instructs OpenMP to schedule this task on a thread
                        // physically closest to node_memory[0].
                        #pragma omp task affinity(node_memory[0])
                        {
                                for(int iqry = beg_idx; iqry < end_idx; iqry++) {
                                        if (qdata[iqry]->converged) {
                                                continue;
                                        }
                                        slotInfo_t *sinfo = slotGet(node, pool);
                                        process_seqs(it,
                                                     sinfo,
                                                     cuseqs,
                                                     cuhmms->cuOP_h+iqry,
                                                     qdata[iqry],
                                                     nseq,
                                                     seqs,
                                                     outinfo);
                                        slotPut(sinfo, pool);
                                }
                        }
                        qry_counter += qry_x_slot;
                }
        }
        return;
}

static int process_seqs(int it,
                        slotInfo_t *sinfo,
                        cudaSeqData_t *cuseqs,
                        oprofile_t *cuOP_h,
                        qryData_t *qry,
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

                //double __t = Wtime();

                //call cuda kernels on (cuseqs->[nseq, offs_d, seqs_d], cuOP_d)
                cuMSVFilter( ctx, sinfo->cuOP_d, F1, nseq, cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuBiasFilter(ctx, sinfo->cuOP_d, F1,       cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuVitFilter( ctx, sinfo->cuOP_d, F2,       cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuFwdFilter( ctx, sinfo->cuOP_d, F3,       cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);
                cuBckFilter( ctx, sinfo->cuOP_d,           cuseqs->seqOff_m, cuseqs->seqBuf_m, stream);

                //__t = Wtime()-__t;
                //printf("time to process %lld seqs in device: %lf secs, model size: %d\n", nseq, __t, qry->om->M); fflush(stdout);
#if 0
                printf("%lld seqs passed MSV filter\n", ctx->msvPassNum_h[0]);
                printf("%lld seqs passed Bias filter\n", ctx->biasPassNum_h[0]);
                printf("%lld seqs passed Viterbi filter\n", ctx->vitPassNum_h[0]);
                printf("%lld seqs passed Forward filter\n", ctx->fwdPassNum_h[0]);
#endif
                long long npass = ctx->fwdPassNum_h[0];

                if (npass) {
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

                        #pragma omp task
                        finishSeqCpu(it,
                                     npass,
                                     seqs_compact,
                                     fwdPassScr,
                                     bckHasOwnScale,
                                     xmxOff,
                                     fwdXmxBuf,
                                     bckXmxBuf,
                                     qry,
                                     outinfo);
                } // if (npass)

                // all of this just to report the correct
                // number of sequences that passed each filter
                // in the output ffs...
                //P7_OPROFILE *om  = p7_oprofile_Copy(qry->om);
                //P7_PIPELINE *pli = p7_pipeline_Create(go, om->M, 100, FALSE, p7_SEARCH_SEQS);
                P7_PIPELINE *pli = p7_pipeline_Create(go, qry->om->M, 100, FALSE, p7_SEARCH_SEQS);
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

                // fold this task's hits and pipeline statistics into the query's shared ones
                #pragma omp critical
                {
                        p7_pipeline_Merge(qry->pli[it], pli);
                }

                //p7_oprofile_Destroy(om);
                p7_pipeline_Destroy(pli);
                //p7_bg_Destroy(bg);
        }

        POP_RANGE;

        return eslOK;
}

static int finishSeqCpu(int it,
                        int nseq,
                        ESL_SQ **seqs_compact,
                        float *fwdPassScr,
                        unsigned char *bckHasOwnScale,
                        long long *xmxOff,
                        float *fwdXmxBuf,
                        float *bckXmxBuf,
                        qryData_t *qry,
                        outputInfo_t *outinfo) {

        PUSH_RANGE(__func__, NVTX_BLUE);
        if (nseq) {

                P7_OPROFILE *om  = NULL;
                P7_BG       *bg  = NULL;
                P7_PIPELINE *pli = NULL;
                P7_TOPHITS  *th  = NULL;

                // private profile, background model, pipeline and hit list for this task
                om  = p7_oprofile_Copy(qry->om);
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

                //__t = Wtime();
                for(int i = 0; i < nseq; i++) {

                        // if there is a free thread give it
                        // the first half of the current workload

                        //printf("[%d], %s: g_work_counter: %d\n", omp_get_thread_num(), __func__, g_work_counter);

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

                                long long *xmxOff_sub = (long long *)Malloc(sizeof(*xmxOff_sub)*(nsub+1));

                                memcpy(seqs_compact_sub, seqs_compact+i, sizeof(*seqs_compact_sub)*nsub);
                                memcpy(fwdPassScr_sub, fwdPassScr+i, sizeof(*fwdPassScr_sub)*nsub);
                                memcpy(bckHasOwnScale_sub, bckHasOwnScale+i, sizeof(*bckHasOwnScale_sub)*nsub);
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

                                #pragma omp task
                                finishSeqCpu(it,
                                             nsub,
                                             seqs_compact_sub,
                                             fwdPassScr_sub,
                                             bckHasOwnScale_sub,
                                             xmxOff_sub,
                                             fwdXmxBuf_sub,
                                             bckXmxBuf_sub,
                                             qry,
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
                //__t = Wtime()-__t;
                //printf("time to finish processing of %lld seqs on host: %lf secs, model size: %d\n", npass, __t, qry->om->M); fflush(stdout);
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
                // fold this task's hits and pipeline statistics into the query's shared ones
                #pragma omp critical
                {
                        p7_tophits_Merge(qry->th[it], th);
                        //p7_pipeline_Merge(qry->pli[it], pli);
                }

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

// test branch to execute output_query
// in a multi-threded fashion
static void output_query(ESL_SQ *qsq,
                         qryData_t *qry,
                         FILE *ofp,
                         FILE *afp,
                         FILE *tblfp,
                         FILE *domtblfp,
                         int tbl_header,
                         int domtbl_header,
                         outputInfo_t *outinfo) {

        ESL_GETOPTS *go = outinfo->go;
        int       textw = outinfo->textw;
        int       maxit = outinfo->maxit;

        if (fprintf(ofp, "Query:       %s  [L=%ld]\n", qsq->name, (long) qsq->n) < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
        if (qsq->acc[0]  != '\0' && fprintf(ofp, "Accession:   %s\n", qsq->acc)  < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
        if (qsq->desc[0] != '\0' && fprintf(ofp, "Description: %s\n", qsq->desc) < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
        if (fprintf(ofp, "\n")                                                   < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }

        int it;
        for(it = 0; it < maxit; it++) {

                P7_TOPHITS   *th = qry->th[it];
                P7_PIPELINE *pli = qry->pli[it];
                int nnew_targets = qry->nnew_targets[it];

                int prv_msa_nseq = 1;

                if (it > 0) {

                        // the msa->nseq and kh->nkeys printed in the
                        // original code are the ones computed at the
                        // previous iteration msa and kh were created
                        // (by p7_tophits_Alignment() and
                        // p7_tophits_CompareRanking(), respectively)
                        ESL_MSA *msa = qry->msa[it-1];
                        int kh_nkeys = qry->kh_nkeys[it-1];

                        // the om->M printed in the original code
                        // is the one computed at the same iteration
                        // om was created (by p7_Builder())
                        int om_M = qry->om_M[it];

                        if (fprintf(ofp, "@@\n")                                               < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                        if (fprintf(ofp, "@@ Round:                  %d\n", it+1)              < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                        if (fprintf(ofp, "@@ Included in MSA:        %d subsequences (query + %d subseqs from %d targets)\n",
                                                msa->nseq, msa->nseq-1, /*kh->nkeys*/kh_nkeys) < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                        if (fprintf(ofp, "@@ Model size:             %d positions\n", om_M)    < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                        if (fprintf(ofp, "@@\n\n")                                             < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }

                        prv_msa_nseq = msa->nseq;
                }

                p7_tophits_Targets(ofp, th, pli, textw); if (fprintf(ofp, "\n\n") < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                p7_tophits_Domains(ofp, th, pli, textw); if (fprintf(ofp, "\n\n") < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }

                ESL_MSA *msa = qry->msa[it];
/*
                // Moved into check_converged() because they
                // set necessary parameters of msa structure
                esl_msa_Digitize(abc, msa, NULL);
                esl_msa_FormatName(msa, "%s-i%d", qsq->name, it+1);
                if (qsq->acc[0]  != '\0') esl_msa_SetAccession(msa, qsq->acc,  -1);
                if (qsq->desc[0] != '\0') esl_msa_SetDesc     (msa, qsq->desc, -1);
                esl_msa_FormatAuthor(msa, "jackhmmer (HMMER %s)", HMMER_VERSION);
*/
                /* Optional checkpointing */
                //if (esl_opt_IsOn(go, "--chkali")) checkpoint_msa(nquery, msa, esl_opt_GetString(go, "--chkali"), it);

                p7_pli_Statistics(ofp, pli, NULL);

                /* Convergence test */
                if (fprintf(ofp, "\n")                                             < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                if (fprintf(ofp, "@@ New targets included:   %d\n", nnew_targets)  < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                if (fprintf(ofp, "@@ New alignment includes: %d subseqs (was %d), including original query\n",
                                        msa->nseq, prv_msa_nseq)                   < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                if (nnew_targets == 0 && msa->nseq <= prv_msa_nseq)
                {
                        if (fprintf(ofp, "@@\n")                                  < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                        if (fprintf(ofp, "@@ CONVERGED (in %d rounds). \n", it+1) < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                        if (fprintf(ofp, "@@\n\n")                                < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                        break;
                }
                else if (it < maxit-1) {
                        if (fprintf(ofp, "@@ Continuing to next round.\n\n") < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }
                }
        }

        int last_iteration = (it == maxit) ? maxit-1 : it;

        P7_TOPHITS   *th = qry->th[last_iteration];
        P7_PIPELINE *pli = qry->pli[last_iteration];
        ESL_MSA     *msa = qry->msa[last_iteration];

        /* Because we destroy/create the hitlist, om, pipeline, and msa above, rather than create/destroy,
         * the results of the last iteration have carried through to us now, and we can output
         * whatever final results we care to.
         */
        if (tblfp)    p7_tophits_TabularTargets(tblfp,    qsq->name, qsq->acc, th, pli, tbl_header);
        if (domtblfp) p7_tophits_TabularDomains(domtblfp, qsq->name, qsq->acc, th, pli, domtbl_header);

        if (afp)
        {
                if (textw > 0) esl_msafile_Write(afp, msa, eslMSAFILE_STOCKHOLM);
                else           esl_msafile_Write(afp, msa, eslMSAFILE_PFAM);

                if (fprintf(ofp,
                            "# Alignment of %d hits satisfying inclusion thresholds saved to: %s\n",
                            msa->nseq, esl_opt_GetString(go, "-A")) < 0) {
                        p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__);
                }
        }
        if (fprintf(ofp, "//\n")  < 0) { p7_Fail("%s:%d: output write failed\n", __FILE__, __LINE__); }

        return;
}

static void write_qry_buffer(int nqry,
                              ESL_SQ **qseqs,
                              qryData_t **qdata,
                              outputInfo_t *outinfo) {

        PUSH_RANGE(__func__, NVTX_WHITE);

        FILE  *ofp      = outinfo->ofp;
        FILE  *afp      = outinfo->afp;
        FILE  *tblfp    = outinfo->tblfp;
        FILE  *domtblfp = outinfo->domtblfp;

        size_t *o_sz      =              (size_t *)Malloc(sizeof(*o_sz     )*nqry);
        size_t *a_sz      = (afp     ) ? (size_t *)Malloc(sizeof(*a_sz     )*nqry) : NULL;
        size_t *tbl_sz    = (tblfp   ) ? (size_t *)Malloc(sizeof(*tbl_sz   )*nqry) : NULL;
        size_t *domtbl_sz = (domtblfp) ? (size_t *)Malloc(sizeof(*domtbl_sz)*nqry) : NULL;

        char **o_buf      =              (char **)Malloc(sizeof(*o_buf     )*nqry);
        char **a_buf      = (afp     ) ? (char **)Malloc(sizeof(*a_buf     )*nqry) : NULL;
        char **tbl_buf    = (tblfp   ) ? (char **)Malloc(sizeof(*tbl_buf   )*nqry) : NULL;
        char **domtbl_buf = (domtblfp) ? (char **)Malloc(sizeof(*domtbl_buf)*nqry) : NULL;

        // generate per-query output in memory, in parallel

        int need_tbl_header    = (tblfp    && !outinfo->tbl_header_done);
        int need_domtbl_header = (domtblfp && !outinfo->domtbl_header_done);

        #pragma omp taskloop
        for(int i = 0; i < nqry; i++) {

                FILE *mem_ofp      =              Open_memstream(o_buf      + i, o_sz      + i);
                FILE *mem_afp      = (afp     ) ? Open_memstream(a_buf      + i, a_sz      + i) : NULL;
                FILE *mem_tblfp    = (tblfp   ) ? Open_memstream(tbl_buf    + i, tbl_sz    + i) : NULL;
                FILE *mem_domtblfp = (domtblfp) ? Open_memstream(domtbl_buf + i, domtbl_sz + i) : NULL;

                output_query(qseqs[i], qdata[i],
                             mem_ofp, mem_afp, mem_tblfp, mem_domtblfp,
                             (i == 0) && need_tbl_header,
                             (i == 0) && need_domtbl_header,
                             outinfo);

                // removed from omp_master() main loop
                reset_query(outinfo->maxit, qdata[i]);

                              fclose(mem_ofp     );
                if (afp     ) fclose(mem_afp     );
                if (tblfp   ) fclose(mem_tblfp   );
                if (domtblfp) fclose(mem_domtblfp);
        }

        // header (if any) has now been emitted into query 0's buffer
        if (nqry > 0) {
                if (need_tbl_header)    outinfo->tbl_header_done    = 1;
                if (need_domtbl_header) outinfo->domtbl_header_done = 1;
        }

        // serialize the writes to files
        for(int i = 0; i < nqry; i++) {

                              Fwrite(o_buf[i],      1, o_sz[i],      ofp);
                if (afp     ) Fwrite(a_buf[i],      1, a_sz[i],      afp);
                if (tblfp   ) Fwrite(tbl_buf[i],    1, tbl_sz[i],    tblfp);
                if (domtblfp) Fwrite(domtbl_buf[i], 1, domtbl_sz[i], domtblfp);

                              free(o_buf[i]     );
                if (afp     ) free(a_buf[i]     );
                if (tblfp   ) free(tbl_buf[i]   );
                if (domtblfp) free(domtbl_buf[i]);
        }

                      free(o_sz     );
        if (afp     ) free(a_sz     );
        if (tblfp   ) free(tbl_sz   );
        if (domtblfp) free(domtbl_sz);

                      free(o_buf     );
        if (afp     ) free(a_buf     );
        if (tblfp   ) free(tbl_buf   );
        if (domtblfp) free(domtbl_buf);

        POP_RANGE;

        return;
}

static int omp_master(ESL_GETOPTS *go, config_t *cfg) {

        FILE            *ofp      = stdout;             /* output file for results (default stdout)        */
        FILE            *afp      = NULL;               /* alignment output file (-A option)               */
        FILE            *tblfp    = NULL;               /* output stream for tabular per-seq (--tblout)    */
        FILE            *domtblfp = NULL;               /* output stream for tabular per-seq (--domtblout) */
        ESL_ALPHABET    *abc      = NULL;               /* sequence alphabet                               */
        int              textw;

// allocated once and then read so create one
        // and point to it from each qryData_t
        P7_BG           *bg       = NULL;                /* null model     */

        // only used to open the db and query files
        int              qformat  = eslSQFILE_UNKNOWN;  /* format of qfile  */
        int              dbformat = eslSQFILE_UNKNOWN;  /* format of dbfile */

        int              maxit;
        int              status   = eslOK;
        int              qstatus  = eslOK;
        int              sstatus  = eslOK;

        int              ndev = cfg->ndev;
        int              *devs = cfg->devs;

        /* Initializations */
        abc           = esl_alphabet_Create(eslAMINO);
        maxit         = esl_opt_GetInteger(go, "-N");
        textw         = (esl_opt_GetBoolean(go, "--notextw") ? 0 : esl_opt_GetInteger(go, "--textw"));

        /* If caller declared input formats, decode them */
        if (esl_opt_IsOn(go, "--qformat")) {
                qformat = esl_sqio_EncodeFormat(esl_opt_GetString(go, "--qformat"));
                if (qformat == eslSQFILE_UNKNOWN) p7_Fail("%s is not a recognized input sequence file format\n", esl_opt_GetString(go, "--qformat"));
        }
        if (esl_opt_IsOn(go, "--tformat")) {
                dbformat = esl_sqio_EncodeFormat(esl_opt_GetString(go, "--tformat"));
                if (dbformat == eslSQFILE_UNKNOWN) p7_Fail("%s is not a recognized sequence database file format\n", esl_opt_GetString(go, "--tformat"));
        }

        /* Initialize a null model.
         * The single-sequence P7_BUILDER needs to see this, to construct its probabilities.
         */
        bg = p7_bg_Create(abc);

        /* Open results output files */
        if (esl_opt_IsOn(go, "-o")          && (ofp      = fopen(esl_opt_GetString(go, "-o"),          "w")) == NULL)
                p7_Fail("Failed to open output file %s for writing\n",                 esl_opt_GetString(go, "-o"));
        if (esl_opt_IsOn(go, "-A")          &&  (afp      = fopen(esl_opt_GetString(go, "-A"),          "w")) == NULL)
                p7_Fail("Failed to open alignment output file %s for writing\n",       esl_opt_GetString(go, "-A"));
        if (esl_opt_IsOn(go, "--tblout")    && (tblfp    = fopen(esl_opt_GetString(go, "--tblout"),    "w")) == NULL)
                p7_Fail("Failed to open tabular per-seq output file %s for writing\n", esl_opt_GetString(go, "--tblout"));
        if (esl_opt_IsOn(go, "--domtblout") && (domtblfp = fopen(esl_opt_GetString(go, "--domtblout"), "w")) == NULL)
                p7_Fail("Failed to open tabular per-dom output file %s for writing\n", esl_opt_GetString(go, "--domtblout"));

        seqStream_t *qry_stream = openSeqStream(cfg->qfile, NULL, abc, qformat);

        int qry_buffer_len = (qry_stream->indexable) ? qry_stream->ntot+1 : // +1 to trigger eslEOF after the first read
                                                       esl_opt_GetInteger(go, "--qry_buffer");

        seqStream_t *seq_stream = openSeqStream(cfg->dbfile, p7_SEQDBENV, abc, dbformat);

        // if the SEQ file is indexable then
        // we'll read it in parallel, so ignore
        // the seq_buffer option and read all of them
        // at once; otherwise use the option value
        int seq_buffer_len = (seq_stream->indexable) ? seq_stream->ntot+1 : // +1 to trigger eslEOF after the first read
                                                       esl_opt_GetInteger(go, "--seq_buffer");

        int req_threads = esl_opt_GetInteger(go, "--cpu");

        const int nstream = esl_opt_GetInteger(go, "--nstream");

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
                .textw       = textw,
                .num_threads = req_threads,
                .maxit       = maxit,
                .nseq_db     = (!esl_opt_IsOn(go, "-Z") && seq_stream->indexable) ? seq_stream->ntot : 0,
        };

        ESL_ALLOC(outinfo.chkhmm_started, sizeof(*outinfo.chkhmm_started)*maxit);
        memset(outinfo.chkhmm_started, 0, sizeof(*outinfo.chkhmm_started)*maxit);


        /* Ready to begin */
        output_header(ofp, go, cfg->qfile, cfg->dbfile);

        // allocate query sequences buffers
        int nqry_curr = 0;
        int nqry_next = 0;

        ESL_SQ **qseqs_curr = NULL;
        ESL_SQ **qseqs_next = NULL;

        ESL_ALLOC(qseqs_curr, sizeof(*qseqs_curr)*qry_buffer_len);
        ESL_ALLOC(qseqs_next, sizeof(*qseqs_next)*qry_buffer_len);

        for(int i = 0; i < qry_buffer_len; i++) {
                qseqs_curr[i] = esl_sq_CreateDigital(abc);
                qseqs_next[i] = esl_sq_CreateDigital(abc);

                esl_sq_GrowTo(qseqs_curr[i], SEQ_PRESIZE);
                esl_sq_GrowTo(qseqs_next[i], SEQ_PRESIZE);
        }

        // allocate query data buffers

        qryData_t **qdata_curr = NULL;
        qryData_t **qdata_next = NULL;

        qryData_t  *qdata_curr_mem = NULL;
        qryData_t  *qdata_next_mem = NULL;

        ESL_ALLOC(qdata_curr, sizeof(*qdata_curr)*qry_buffer_len);
        ESL_ALLOC(qdata_next, sizeof(*qdata_curr)*qry_buffer_len);
        ESL_ALLOC(qdata_curr_mem, sizeof(*qdata_curr_mem)*qry_buffer_len);
        ESL_ALLOC(qdata_next_mem, sizeof(*qdata_next_mem)*qry_buffer_len);

        PUSH_RANGE("Init query bufs", NVTX_CYAN);

        for(int i = 0; i < qry_buffer_len; i++) {

                qdata_curr[i] = qdata_curr_mem + i;
                qdata_next[i] = qdata_next_mem + i;

                query_init(maxit, &outinfo, bg, qdata_curr[i]);
                query_init(maxit, &outinfo, bg, qdata_next[i]);
        }

        POP_RANGE;

        p7_bg_Destroy(bg); // used only to create Builders

        // allocate db sequences buffers
        int nseq_curr = 0;
        int nseq_next = 0;

        ESL_SQ **seqs_curr = NULL;
        ESL_SQ **seqs_next = NULL;

        ESL_ALLOC(seqs_curr, sizeof(*seqs_curr)*seq_buffer_len);
        ESL_ALLOC(seqs_next, sizeof(*seqs_next)*seq_buffer_len);

        for(int i = 0; i < seq_buffer_len; i++) {
                seqs_curr[i] = esl_sq_CreateDigital(abc);
                seqs_next[i] = esl_sq_CreateDigital(abc);

                esl_sq_GrowTo(seqs_curr[i], SEQ_PRESIZE);
                esl_sq_GrowTo(seqs_next[i], SEQ_PRESIZE);
        }

        const int sortseq = esl_opt_IsUsed(go, "--sortseq") ? 1 : 0;
        const int verbose = esl_opt_IsUsed(go, "-v") ? 1 : 0;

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
                if (qry_stream->indexable) {
                        printf("\tquery records: %d (indexable, single parallel load)\n", qry_stream->ntot);
                } else {
                        printf("\tquery source: binary/pressed (serial load)\n");
                }
                printf("\tquery buffer length: %d\n", qry_buffer_len);
                if (seq_stream->indexable) {
                        printf("\tdbase records: %d (indexable, single parallel load)\n", seq_stream->ntot);
                } else {
                        printf("\tdbase source: binary/pressed (serial load)\n");
                }
                printf("\tdbase buffer length: %d\n", seq_buffer_len);
                printf("\tmaximum no. of iterations for convergence: %d\n", maxit);
                // to be implemented yet
                //if      (!g_do_proc_work)     { printf("\tDRY RUN - skip GPU/CPU processing\n"); }
                //else if (!g_do_proc_cpu_work) { printf("\tDRY RUN - do GPU but skip CPU processing\n"); }
                //printf("omp_get_max_task_priority(): %d\n", omp_get_max_task_priority());
                printf("\n");
        } else {
                for(int d = 0; d < ndev; d++) {
                        CHECK_CUDA(cudaSetDevice(devs[d]));
                }
        }

        PUSH_RANGE("Allocate CUDA buffers", NVTX_PURPLE);

        cudaSeqData_t *cuseqs_curr = getCudaSeqbuf(ndev, devs, seq_buffer_len, INITIAL_SEQLEN_ALLOC_SIZE);
        cudaSeqData_t *cuseqs_next = getCudaSeqbuf(ndev, devs, seq_buffer_len, INITIAL_SEQLEN_ALLOC_SIZE);

        // cu_hpc_jackhmmer makes a much simplier use of the cudaHmmData_t
        // compared to cu_hpc_hmmsearch. Each one is allocated separately,
        // whereas in hmmsearch a single allocation is used for each chunk in
        // order to reduce allocation overhead. Also, models here are
        // generated, not read from file, so the cudaHmmData_t fields offs and
        // (alloc_size, memptr_h) are not used.
        cudaHmmData_t *cuhmms_curr = getCudaHmmbuf(qry_buffer_len);

        optProfileInit(devs[0]);

        double t_setup = Wtime();

        slotPool_t *pool = NULL;

        #pragma omp parallel num_threads(req_threads)
        #pragma omp single
        {
                #pragma omp task
                pool = slotPoolCreate(ndev, devs, nstream, seq_buffer_len,
                                      INITIAL_SEQLEN_ALLOC_SIZE, INITIAL_DEV_OPROFILE_SIZE);

                // first sequence buffer
                #pragma omp task
                sstatus = get_seq_buffer(sortseq, seq_stream, seq_buffer_len, &nseq_curr, seqs_curr, cuseqs_curr);

                //load the first qry buffer
                #pragma omp task
                qstatus = get_qry_buffer(qry_stream, qry_buffer_len, &nqry_curr, qseqs_curr);
        }

        POP_RANGE;

        t_setup = Wtime()-t_setup;

        long long nqry_buf_processed = 0;

        double t_proc = Wtime();

        #pragma omp parallel num_threads(req_threads)
        {
                #pragma omp single
                {
                        PUSH_RANGE("Compute loop", NVTX_GREEN);

                        // true if the first read returned the whole sequence file: the
                        // same buffer then serves every query buffer and every iteration,
                        // and no other sequence buffer is read or swapped in
                        const int single_seq_buf = (sstatus == eslEOF);

                        // if the last get_qry_buffer() returned EOF only one more iteration remains
                        int last_qry_it = (qstatus == eslEOF);

                        while(1) {

                                //printf("%s:%d: processing a full query buffer...\n", __func__, __LINE__); fflush(stdout);

                                // in the background: write the results of the previous
                                // query buffer, if there is one, then prefetch the next
                                // query buffer if there are more queries in the file

                                // skip the overhead of generating no-op tasks
                                if (nqry_next > 0 || !last_qry_it) {
                                        #pragma omp task
                                        {
                                                if(nqry_next > 0) {// this is false the first iteration
                                                        // writes the results of these queries and then resets them
                                                        write_qry_buffer(nqry_next, qseqs_next, qdata_next, &outinfo);
                                                        //reset_qry_buffer(nqry_next, qdata_next, &outinfo);
                                                }
                                                nqry_next = 0;
                                                if (!last_qry_it) {
                                                        qstatus = get_qry_buffer(qry_stream, qry_buffer_len, &nqry_next, qseqs_next);
                                                }
                                        }
                                }

                                // global counter of converged queries
                                g_nqconverged = 0;
#ifdef USE_NVTX
                                char it_string[32];
#endif
                                for (int it = 0; it < maxit; it++) {
#ifdef USE_NVTX
                                        snprintf(it_string, sizeof(it_string), "it%d", it);
#endif
                                        PUSH_RANGE(it_string, NVTX_GREY);

                                        // initialize the iteration-dependant structures...
                                        #pragma omp taskloop
                                        for(int i = 0; i < nqry_curr; i++) {
                                                if (qdata_curr[i]->converged) continue;
                                                get_query_data(it, qseqs_curr[i], qdata_curr[i], cuhmms_curr->cuOP_h+i, go, &outinfo);
                                        }

                                        int last_seq_it = single_seq_buf;

                                        while(1) {
                                                // the taskgroup ends when the search of this sequence buffer
                                                // is complete, including the tasks created by process_seqs()
                                                // and finishSeqCpu(), and the prefetch of the next buffer
#pragma omp taskgroup
                                                {
                                                        // don't fill another seq buffer if we are at the last
                                                        // iteration of both the sequences and query loops
                                                        // (we would re-read the initial part of the file and
                                                        // won't use it)
                                                        if (!last_seq_it || !last_qry_it || it < maxit-1) {
                                                                // (with a single sequence buffer there is nothing to prefetch)
                                                                if(!single_seq_buf) {
                                                                        #pragma omp task
                                                                        sstatus = get_seq_buffer(sortseq, seq_stream, seq_buffer_len, &nseq_next, seqs_next, cuseqs_next);
                                                                }
                                                        }
                                                        // generates "nslot" stasks
                                                        proc_buffers(it, nseq_curr, seqs_curr, cuseqs_curr, nqry_curr, qdata_curr, cuhmms_curr, pool, &outinfo);
                                                }
                                                // implied barrier at the end of a task group

                                                if(!single_seq_buf) {
                                                        swap_int(&nseq_curr, &nseq_next);
                                                        swap_ptr((void **)&seqs_curr, (void **)&seqs_next);
                                                        swap_ptr((void **)&cuseqs_curr, (void **)&cuseqs_next);
                                                }

                                                if (last_seq_it) break;
                                                last_seq_it = (sstatus == eslEOF);
                                        }

                                        // update the "converged" flags so that next
                                        // iterations are skipped for converged queries

                                        #pragma omp taskloop
                                        for(int i = 0; i < nqry_curr; i++) {
                                                if (qdata_curr[i]->converged) continue;
                                                check_converged(it, qseqs_curr[i], qdata_curr[i], &outinfo);
                                        }

                                        POP_RANGE;

                                        // if all queried converged no need
                                        // to continue with iterations (the
                                        // useless read to sequence file
                                        // are quite expensive)
                                        if (g_nqconverged == nqry_curr) break;
                                }

                                // wait for the task that writes the previous results and
                                // prefetches the next query buffer, in case it is still running
#pragma omp taskwait

                                if (verbose) {
                                        nqry_buf_processed += nqry_curr;
                                        printf("\rqueries processed: %6lld", nqry_buf_processed);
                                        fflush(stdout);
                                }

                                swap_int(&nqry_curr, &nqry_next);
                                swap_ptr((void **)&qseqs_curr, (void **)&qseqs_next);
                                swap_ptr((void **)&qdata_curr, (void **)&qdata_next);

                                // if this was the last it exit; otherwise if
                                // the get_qry_buffer() above read the last
                                // part of the model file make the next
                                // iteration final

                                // if we have done the last query iteration
                                // or in the previour query iteration we read
                                // exactly all the queries (qstatus was eslOK
                                // and thus last_qry_it is 0) and so
                                // during this iteration we read 0 queries
                                if (last_qry_it || (nqry_curr == 0)) break;

                                // is we read some queries then if qstatus
                                // is eslEOF do one more iteration and then
                                // break
                                last_qry_it = (qstatus == eslEOF);
                        }

                        POP_RANGE;
                } //end single
        } //end parallel

        t_proc = Wtime()-t_proc;

        double t_cleanup = Wtime();

        #pragma omp parallel num_threads(req_threads)
        #pragma omp single
        {
                #pragma omp task
                {
                        PUSH_RANGE("Generate output", NVTX_BLUE);
                        if (nqry_next) {
                                // writes the results of these queries and then resets them
                                write_qry_buffer(nqry_next, qseqs_next, qdata_next, &outinfo);
                        }

                        // the other query data buffer needs to be reset explicitly
                        reset_qry_buffer(nqry_curr, qdata_curr, &outinfo);

                        //reset_qry_buffer(nqry_next, qdata_next, &outinfo);

                        //if      (qstatus == eslEFORMAT) p7_Fail("Parse failed (sequence file %s):\n%s\n", qfp->filename, esl_sqfile_GetErrorBuf(qfp));
                        //else if (qstatus != eslEOF)     p7_Fail("Unexpected error %d reading sequence file %s", qstatus, qfp->filename);

                        /* Terminate outputs - any last words?
                        */
                        if (tblfp)    p7_tophits_TabularTail(tblfp,    "jackhmmer", p7_SEARCH_SEQS, cfg->qfile, cfg->dbfile, go);
                        if (domtblfp) p7_tophits_TabularTail(domtblfp, "jackhmmer", p7_SEARCH_SEQS, cfg->qfile, cfg->dbfile, go);
                        if (ofp &&    fprintf(ofp, "[ok]\n") < 0) {
                                //ESL_EXCEPTION_SYS(eslEWRITE, "write failed");
                                p7_Fail("%s:%d: fatal exception\n", __FILE__, __LINE__);
                        }
                        POP_RANGE;

                        PUSH_RANGE("Cleanup hmmer data", NVTX_YELLOW);
                        // cleanup query buffers
                        for(int i = 0; i < qry_buffer_len; i++) {
                                // current buffers
                                esl_sq_Destroy(qseqs_curr[i]);

                                free(qdata_curr[i]->th);
                                free(qdata_curr[i]->pli);
                                free(qdata_curr[i]->msa);
                                free(qdata_curr[i]->om_M);
                                free(qdata_curr[i]->kh_nkeys);
                                free(qdata_curr[i]->nnew_targets);

                                esl_keyhash_Destroy(qdata_curr[i]->kh);
                                p7_builder_Destroy(qdata_curr[i]->bld);

                                // next buffers
                                esl_sq_Destroy(qseqs_next[i]);

                                free(qdata_next[i]->th);
                                free(qdata_next[i]->pli);
                                free(qdata_next[i]->msa);
                                free(qdata_next[i]->om_M);
                                free(qdata_next[i]->kh_nkeys);
                                free(qdata_next[i]->nnew_targets);
                                esl_keyhash_Destroy(qdata_next[i]->kh);
                                p7_builder_Destroy(qdata_next[i]->bld);
                        }
                        free(qseqs_curr);
                        free(qseqs_next);
                        free(qdata_curr);
                        free(qdata_next);
                        free(qdata_curr_mem);
                        free(qdata_next_mem);

                        // cleanup sequence buffers
                        for(int i = 0; i < seq_buffer_len; i++) {
                                esl_sq_Destroy(seqs_curr[i]);
                                esl_sq_Destroy(seqs_next[i]);
                        }
                        free(seqs_curr);
                        free(seqs_next);

                        //esl_sqfile_Close(qfp);
                        //esl_sqfile_Close(dbfp);

                        closeSeqStream(seq_stream);
                        closeSeqStream(qry_stream);

                        free(outinfo.chkhmm_started);

                        esl_alphabet_Destroy(abc);

                        if (ofp      != stdout) fclose(ofp);
                        if (afp      != NULL)   fclose(afp);
                        if (tblfp    != NULL)   fclose(tblfp);
                        if (domtblfp != NULL)   fclose(domtblfp);

                        POP_RANGE;
                }

                #pragma omp task
                destroyCudaSeqbuf(cuseqs_curr);

                #pragma omp task
                destroyCudaSeqbuf(cuseqs_next);

                #pragma omp task
                destroyCudaHmmbuf(cuhmms_curr);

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

        ESL_GETOPTS *go      = NULL;        /* command line processing                 */
        config_t     cfg;                 /* configuration data                      */
        int          status  = eslOK;

        /* Set processor specific flags */
        impl_Init();

        /* Initialize what we can in the config structure (without knowing the alphabet yet)
        */
        cfg.qfile      = NULL;
        cfg.dbfile     = NULL;

        /* glibc hands freed heap memory back to the kernel between the per-item
         * allocations of the loaders and the tail tasks; on many-core machines the
         * refaults and the mmap_lock traffic they cause dominate (measured: 44 s of
         * kernel time and 2.2 M minor faults in a GH200 run). Keep freed memory in
         * the arenas and grow them in large steps instead. */
        mallopt(M_TRIM_THRESHOLD, 1L << 30);        /* never trim below 1 GB of free top */
        mallopt(M_TOP_PAD,        256L << 20);      /* grow heaps 256 MB at a time */
        mallopt(M_MMAP_THRESHOLD, 32L << 20);       /* glibc's max; big arrays stay in the arenas */

        /* Initializations */
        p7_FLogsumInit();                /* we're going to use table-driven Logsum() approximations at times */
        process_commandline(argc, argv, &go, &cfg.qfile, &cfg.dbfile);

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
