/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#ifndef __HPC_STREAM_H__
#define __HPC_STREAM_H__

#include "hpc_globals.h"

/* hmmStream_t
 * Wraps an HMM input file for reading. A plain-ASCII HMM on a regular file is
 * mmap'd (<base>/<fsize>) with a per-record byte-offset index (<offs>, <ntot>
 * records, <offs>[ntot]==fsize sentinel) so models can be parsed in parallel
 * (indexable==1); <curr> is the streaming cursor. Otherwise a serial P7_HMMFILE
 * <hfp> is used (indexable==0) and the mmap fields are unused.
 * Built by openHmmStream(); released by closeHmmStream().
 */
typedef struct {
        char *file_name;

        int indexable;         /* 1 = plain seekable HMM -> mmap+index; 0 = fallback P7_HMMFILE   */
        P7_HMMFILE *hfp;       /* fallback streaming path (used only when !indexable)             */

        char *base;            /* mmap of the whole file                                          */
        size_t fsize;

        size_t *offs;          /* offs[i] = byte start of record i; offs[ntot] = fsize (sentinel) */
        int offs_alloc;

        int ntot;
        int curr;              /* streaming cursor                                                */
} hmmStream_t;

/* seqStream_t
 * Wraps a sequence input file for reading. A plain FASTA on a regular file is
 * mmap'd (<base>/<fsize>) with a '>'-record byte-offset index (<offs>, <ntot>
 * records, <offs>[ntot]==fsize sentinel) so records can be parsed in parallel
 * (indexable==1); <curr> is the streaming cursor, which readSeqStream() rewinds
 * to 0 on EOF. Otherwise a serial ESL_SQFILE <dbfp> is used (indexable==0) and
 * the mmap fields are unused.
 * Built by openSeqStream(); released by closeSeqStream().
 */
typedef struct {
        char        *file_name;

        int          indexable;    /* 1 = plain seekable FASTA -> mmap+index; 0 = fallback ESL_SQFILE */
        ESL_SQFILE  *dbfp;         /* fallback streaming path (used only when !indexable)             */

        /* how <dbfp> was opened, so a non-rewindable stream can be re-opened
         * for another pass over the database (see readSeqStream())            */
        const ESL_ALPHABET *abc;   /* NULL if opened non-digital                                      */
        const char  *env;          /* env var searched for the file, or NULL                          */
        int          format;       /* format code passed to openSeqStream()                           */
        int          read_fully;   /* 1 = file was read to the end; the next read must reset the stream first */

        char        *base;         /* mmap of the whole file                                          */
        size_t       fsize;

        size_t      *offs;         /* offs[i] = byte start of record i; offs[ntot] = fsize (sentinel) */
        int          offs_alloc;

        int          ntot;
        int          curr;         /* streaming cursor                                                */
} seqStream_t;

#ifdef __cplusplus
extern "C" {
#endif

/* openHmmStream()
 * Open an HMM input file for reading.
 *
 * If <filename> is a plain-ASCII HMMER save file on a regular (seekable) file it
 * is mmap'd and a per-record byte-offset index is built so models can be parsed
 * in parallel (stream->indexable == 1). Otherwise a serial P7_HMMFILE fallback
 * is opened (indexable == 0) -- e.g. pressed/binary .h3m, gzip, or stdin sources.
 *
 * Returns a heap-allocated hmmStream_t (free with closeHmmStream()); p7_Fail's
 * on open/index errors.
 */
hmmStream_t *openHmmStream(const char *filename);

/* readHmmStream()
 * Read the next batch of up to <buf_len> HMMs from <stream> into <buf>,
 * converting each model into an optimized profile (plus its bg, a dummy
 * stats-only pipeline, and tophits) in the matching hmmBuffer_t slot.
 *
 *   <buf>   - array of >= <buf_len> pre-allocated hmmBuffer_t*; filled in file
 *             order into buf[0 .. *nread-1].
 *   <nread> - out: number of models actually read.
 *   <go>,<abc> - used to configure/convert each profile.
 *
 * Indexable streams parse the batch in parallel (one task per model); otherwise
 * models are read serially. The read is SINGLE-PASS: it advances an internal
 * cursor and never rewinds.
 *
 * Returns eslOK while models remain, eslEOF once the file is exhausted.
 */
int readHmmStream(hmmStream_t *stream, int buf_len, hmmBuffer_t **buf, int *nread, ESL_GETOPTS *go, ESL_ALPHABET *abc);

/* closeHmmStream()
 * Release <stream>: unmap the file and free the offset index (indexable path),
 * or close the fallback P7_HMMFILE, then free the hmmStream_t itself.
 */
void closeHmmStream(hmmStream_t *stream);


/* openSeqStream()
 * Open a sequence input file for reading.
 *
 * If <filename> is a plain FASTA on a regular (seekable) file AND <format> is
 * FASTA or unknown, it is mmap'd and a '>'-record byte-offset index is built for
 * parallel parsing (stream->indexable == 1). Otherwise a fallback ESL_SQFILE is
 * opened (indexable == 0): esl_sqfile_OpenDigital() when <abc> != NULL, else
 * esl_sqfile_Open() (in which case the caller must SetDigital before reading
 * digitally).
 *
 *   <env>    - env var naming a directory to search for the file (e.g.
 *              p7_SEQDBENV), or NULL.
 *   <abc>    - alphabet used to open the fallback digitally / digitize records.
 *   <format> - eslSQFILE_UNKNOWN to autodetect, or a forced eslSQFILE_* code;
 *              the mmap path is taken only for FASTA/unknown.
 *
 * Returns a heap-allocated seqStream_t (free with closeSeqStream()); p7_Fail's
 * on open/index errors.
 */
seqStream_t *openSeqStream(const char *filename, const char *env, const ESL_ALPHABET *abc,int format);

/* readSeqStream()
 * Read the next batch of up to <buf_len> sequences from <stream> into <buf>,
 * returning the count in <*nread> and their aggregate residue length in
 * <*totlen>.
 *
 *   <buf> - array of >= <buf_len> pre-allocated DIGITAL ESL_SQ
 *           (esl_sq_CreateDigital); filled in file order into buf[0 .. *nread-1].
 *
 * Indexable streams are parsed in parallel and rewind their cursor at EOF;
 * otherwise sequences are read serially with esl_sqio_Read() and the stream is
 * reset lazily -- at the start of the call following the one that reported
 * eslEOF, so a single-pass read never pays for a reset it doesn't need. A
 * seekable file is rewound, a .gz is re-opened; stdin and pipes cannot be     
 * replayed and p7_Fail() there.
 *
 * Returns eslOK while sequences remain, eslEOF once the file is exhausted.
 */
int readSeqStream(seqStream_t *stream, int buf_len, ESL_SQ **buf, int *nread, long long *totlen);

/* closeSeqStream()
 * Release <stream>: unmap the file and free the offset index (indexable path),
 * or close the fallback ESL_SQFILE, then free the seqStream_t itself.
 */
void closeSeqStream(seqStream_t *stream);

#ifdef __cplusplus
}
#endif

#endif
