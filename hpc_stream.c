/*
 * SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Written by Mauro Bisson <maurob@nvidia.com>
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <omp.h>

#include <sys/mman.h>
#include <sys/stat.h>

#include "esl_sqio.h"
#include "hmmer.h"

#include "utils.h"

#include "cudamacro.h"
#include "hpc_stream.h"

/* 
 * Put a serial (non-indexable) stream back at its first record, so that the
 * next pass over the database starts from the beginning.
 *
 * A seekable file is simply rewound. Anything that cannot seek -- a .gz fed
 * through a decompressor pipe, most notably -- is closed and re-opened, which
 * restarts the decompressor from the top of the file. That costs one extra
 * decompression per pass, which is what a rewind would have cost anyway.
 *
 * anything that isn't a regualr file cannot be recovered: it is neither
 * seekable nor re-openable, and its bytes are gone once consumed. Re-opening
 * it would silently yield an empty second pass, so we fail loudly instead.
 */
static void reset_seq_stream(seqStream_t *stream);

// HMM model-stream ////////////

static int hmm_is_indexable(const char *magic, const char *filename) {

        if (!magic || !filename) {
                p7_Fail("%s:%d: invalid parameter(s)\n", __FILE__, __LINE__);
        }
        const int magic_len = strlen(magic);

        FILE *fp = Fopen(filename, "r");
        size_t n = getFsize(filename);

        size_t i = 0;
        while (i < n) {
                int c = fgetc(fp);
                if (!isspace(c)) {
                        ungetc(c, fp);
                        break;
                }
                i++;
        }

        int is_ascii = 0;
        if (i+magic_len <= n) {
                char *buf = (char *)Malloc(sizeof(*buf)*magic_len);
                Fread(buf, magic_len, 1, fp);
                is_ascii = !memcmp(buf, magic, magic_len);
                free(buf);
        }

        fclose(fp);

        return is_ascii;
}

hmmStream_t *openHmmStream(const char *filename) {

        if (!filename) {
                p7_Fail("%s:%d: invalid parameter(s)\n", __FILE__, __LINE__);
        }

        const char MAGIC[] = "HMMER";
        const int MAGIC_LEN = sizeof(MAGIC)-1;

        hmmStream_t *stream = (hmmStream_t *)Malloc(sizeof(*stream));
        memset(stream, 0, sizeof(*stream));

        stream->file_name = strdup(filename);

        if (!hmm_is_indexable(MAGIC, filename)) {

                // not an ASCII files, setup
                // a P7_HMMFILE and return
                stream->indexable = 0;

                int status = p7_hmmfile_Open(filename, NULL, &stream->hfp, NULL);
                if(status != eslOK) {
                        p7_Fail("%s:%d: reopening the hmm shouldn't have failed.\n", __FILE__, __LINE__);
                }
                return stream;
        }

        stream->indexable = 1;
        stream->base = (char *)Map_file_ro(filename, &stream->fsize);
        madvise(stream->base, stream->fsize, MADV_SEQUENTIAL);

        // now do a single pass of file data
        // to find out profile offsets and
        // store them in stream->offs

        // initial guess
        stream->offs_alloc = ONE_MB;
        stream->offs = (size_t *)Malloc(sizeof(*stream->offs)*stream->offs_alloc);

        stream->ntot = 0;

        // this can be made multi-thread, if necessary
        const char *base = stream->base;
        const char *end  = base + stream->fsize;

        int count = 0;

        DBG_TIME_BEG(index_time);

        // loop thorough file in search of all the
        // lines starting with the magic string "^HMMER"
        if (stream->fsize >= MAGIC_LEN &&
            memcmp(base, MAGIC, MAGIC_LEN) == 0) {
                stream->offs[count++] = 0;
        }

        const char *p    = base;
        while ((p = (const char *)memchr(p, '\n', end-p)) != NULL) {

                p++; // skip to char next to '\n', (if present)

                if (end-p >= MAGIC_LEN) {
                        if (memcmp(p, MAGIC, MAGIC_LEN)) {
                                // no "^HMMER" match, continue
                                continue;
                        }
                        if (count == stream->offs_alloc) {
                                stream->offs_alloc *= 2;
                                stream->offs = Realloc(stream->offs , sizeof(*stream->offs)*stream->offs_alloc);
                        }
                        stream->offs[count++] = (size_t)(p - base);
                }
        }

        if (count == 0) {
                p7_Fail("%s:%d: no HMMER3 records in %s (binary/pressed file?)", __FILE__, __LINE__, filename);
        }

        if (count == stream->offs_alloc) { // room for the sentinel
                stream->offs_alloc += 1;
                stream->offs = Realloc(stream->offs, stream->offs_alloc*sizeof(*stream->offs));
        }
        stream->offs[count] = stream->fsize;

        stream->ntot = count;
        stream->curr = 0;

        DBG_TIME_END(index_time);

        return stream;
}

void closeHmmStream(hmmStream_t *stream) {

        if (!stream) return;

        free(stream->file_name);

        if (!stream->indexable) {
                p7_hmmfile_Close(stream->hfp);
        } else {
                Unmap_file(stream->base, stream->fsize);
                free(stream->offs);
        }

        free(stream);

        return;
}

// Fills one entry of a model buffer from the model <hmm> just read from the
// file: the optimized profile and its null model, plus the hit list and the
// pipeline in which the tasks that search this model merge their results.
// That pipeline only accumulates statistics and is never used for a search,
// so it is created with the smallest model and sequence sizes.
static void setup_hmm_entry(hmmBuffer_t *entry,
                            P7_HMM *hmm,
                            ESL_GETOPTS *go,
                            ESL_ALPHABET *abc) {

        P7_PROFILE *gm = p7_profile_Create(hmm->M, abc);

        entry->bg = p7_bg_Create(abc);
        entry->om = p7_oprofile_Create(hmm->M, abc);

        p7_ProfileConfig(hmm, entry->bg, gm, 10, p7_LOCAL);
        p7_oprofile_Convert(gm, entry->om);
#if 0
        printOprofile(entry->om);
        exit(1);
#endif
        entry->th  = p7_tophits_Create();
        entry->pli = p7_pipeline_Create(go, 1, 1, FALSE, p7_SEARCH_SEQS);
        p7_pli_NewModel(entry->pli, entry->om, entry->bg);

        p7_profile_Destroy(gm);

        return;
}

// Serial reader, for a model file that cannot be indexed: reads the next
// <buffer_size> models of <stream>, one after the other, into <hmms>.
// <*nread> gets how many were read. Returns eslEOF once the end of the
// file is reached, eslOK otherwise.
static int load_hmms_ser(hmmStream_t *stream,
                         hmmBuffer_t **hmms,
                         int buffer_size,
                         int *nread,
                         ESL_GETOPTS *go,
                         ESL_ALPHABET *abc) {

        int status = eslOK;
        int n = 0;

        PUSH_RANGE(__func__, NVTX_WHITE);

        while (n < buffer_size) {

                P7_HMM *hmm = NULL;

                status = p7_hmmfile_Read(stream->hfp, &abc, &hmm);
                if (status != eslOK) break;

                setup_hmm_entry(hmms[n], hmm, go, abc);
                p7_hmm_Destroy(hmm);

                n++;
        }
        *nread = n;

        switch(status) {
                case eslEOD:       p7_Fail("read failed, HMM file %s may be truncated?", stream->file_name);      break;
                case eslEFORMAT:   p7_Fail("bad file format in HMM file %s",             stream->file_name);      break;
                case eslEINCOMPAT: p7_Fail("HMM file %s contains different alphabets",   stream->file_name);      break;
                case eslOK:        /* the buffer is full: there may be more models in the file */
                case eslEOF:       /* do nothing. EOF is what we want. */                                         break;
                default:           p7_Fail("Unexpected error (%d) in reading HMMs from %s", status, stream->file_name);
        }

        POP_RANGE;

        return status;
}

static int load_hmms_par(hmmStream_t *stream,
                         hmmBuffer_t **hmms,
                         int buffer_size,
                         int *nread,
                         ESL_GETOPTS *go,
                         ESL_ALPHABET *abc) {

        PUSH_RANGE(__func__, NVTX_WHITE);
        DBG_TIME_BEG(total);

        int start = stream->curr;

        nread[0] = MIN(buffer_size, stream->ntot - start);
        if (nread[0] == 0) {
                POP_RANGE;
                return eslEOF;
        }

        int ntask = MAX_HMM_READ_TASKS;
        if (ntask == 0) {
                ntask = MIN(nread[0], MAX_HMM_TASKS_PER_THREAD*omp_get_max_threads());
        }
        ntask = MIN(ntask, nread[0]);

        stream->curr += nread[0];

        #pragma omp taskloop num_tasks(ntask)
        for (int i = 0; i < nread[0]; i++) {

                const char *buf = stream->base + stream->offs[start + i];
                const int   len = stream->offs[start + i+1] - stream->offs[start + i];

                // we can't assing more than one hmm models to a task because
                // reading multiple records from one OpenBuffer handle is not
                // supported. HMMER only ever reads a single record per
                // buffered handle, so the multi-record path will hit an
                // unguarded ftello(hfp->f) where hfp->f == NULL.

                P7_HMMFILE *mh = NULL;
                if (p7_hmmfile_OpenBuffer(buf, len, &mh) != eslOK) {
                        p7_Fail("%s:%d: OpenBuffer failed for record %d", __FILE__, __LINE__, i);
                }

                ESL_ALPHABET *abc_t = abc;   /* non-NULL: Read validates, never reallocs */
                P7_HMM       *hmm   = NULL;

                if (p7_hmmfile_Read(mh, &abc_t, &hmm) != eslOK) {
                        p7_Fail("%s:%d: read failed at record %d", __FILE__, __LINE__, i);
                }

                setup_hmm_entry(hmms[i], hmm, go, abc);
                p7_hmm_Destroy(hmm);

                p7_hmmfile_Close(mh);
        }

        DBG_TIME_END(total);
        POP_RANGE;

        return (stream->curr >= stream->ntot) ? eslEOF : eslOK;
}

int readHmmStream(hmmStream_t *stream,
                  int buf_len,
                  hmmBuffer_t **buf,
                  int *nread,
                  ESL_GETOPTS *go,
                  ESL_ALPHABET *abc) {

        int status;

        if (!stream->indexable) { status = load_hmms_ser(stream, buf, buf_len, nread, go, abc); }
        else                    { status = load_hmms_par(stream, buf, buf_len, nread, go, abc); }

        return status;
}

// Sequence-stream ////////////

// Can this file be read from the start a second time? Only a regular file
// can: a seekable one by rewinding, a .gz by re-opening (which just re-spawns
// the decompressor). stdin and anything that isn't a regular file -- a FIFO, a
// process substitution such as <(zcat db.gz) -- hand over their bytes once and
// cannot be replayed.
//
// This is the precondition of reset_seq_stream(). Note that
// esl_sqfile_IsRewindable() is NOT a substitute: it only tests for gzip and
// stdin (see sqascii_IsRewindable()), so it answers TRUE for a FIFO, which
// cannot be rewound at all.
static int seq_is_replayable(const char *filename) {

        if (strcmp(filename, "-") == 0) return 0;

        struct stat st;
        return (stat(filename, &st) == 0 && S_ISREG(st.st_mode));
}

// Eligible for the mmap+index path iff: a regular seekable file (not .gz, not
// stdin) whose first non-whitespace byte is '>' (FASTA). This rejects binary
// NCBI/FM-index (they don't start with '>') and non-seekable sources.
static int seq_is_indexable(const char *filename) {

        size_t n = strlen(filename);

        if (n >= 3 && strcmp(filename + n - 3, ".gz") == 0) return 0;
        if (!seq_is_replayable(filename))                   return 0;  // covers stdin + non-regular

        FILE *fp = Fopen(filename, "r");
        int c;

        while ((c = fgetc(fp)) != EOF && isspace(c)) ;   /* skip leading blank/whitespace */
        fclose(fp);

        return (c == '>');
}

seqStream_t *openSeqStream(const char *filename,
                            const char *env,
                            const ESL_ALPHABET *abc,
                            int format) {
        if (!filename) {
                p7_Fail("%s:%d: invalid parameter(s)\n", __FILE__, __LINE__);
        }

        seqStream_t *stream = (seqStream_t *)Malloc(sizeof(*stream));
        memset(stream, 0, sizeof(*stream));

        stream->file_name = strdup(filename);

        // remembered so that a non-rewindable <dbfp> can be re-opened
        // for another pass over the database (see reset_seq_stream())
        stream->abc    = abc;
        stream->env    = env;
        stream->format = format;

        int can_index = (format == eslSQFILE_UNKNOWN ||
                         format == eslSQFILE_FASTA)
                        && seq_is_indexable(filename);

        if (!can_index) {

                stream->indexable = 0;

                // Fallback: open a normal sequence file (autodetect format).
                // If abc==NULL, the caller will be responsible for calling
                // esl_sqfile_SetDigital(stream->dbfp, abc), if needed
                int status = (abc != NULL)
                        ? esl_sqfile_OpenDigital(abc, filename, format, env, &stream->dbfp)  /* jackhmmer: abc known up front */
                        : esl_sqfile_Open       (     filename, format, env, &stream->dbfp); /* hmmsearch: SetDigital later   */

                switch (status) {
                        case eslOK:        break;
                        case eslENOTFOUND: p7_Fail("Failed to open sequence file %s for reading\n",            filename);
                        case eslEFORMAT:   p7_Fail("Sequence file %s is empty or misformatted\n",              filename);
                        case eslEINVAL:    p7_Fail("Can't autodetect format of a stdin or .gz seqfile (%s)\n", filename);
                        default:           p7_Fail("Unexpected error %d opening sequence file %s\n",   status, filename);
                }

                // <ntot> is left 0: counting the records would mean an extra
                // pass over the file, and only the indexable path needs it.

                return stream;
        }

        DBG_TIME_BEG(index_time);

        stream->indexable = 1;
        stream->base = (char *)Map_file_ro(filename, &stream->fsize);
        madvise(stream->base, stream->fsize, MADV_SEQUENTIAL);

        /* Record starts = '>' at column 0: offset 0 (if present), then every "\n>". */
        stream->offs_alloc = ONE_MB;
        stream->offs = (size_t *)Malloc(sizeof(*stream->offs)*stream->offs_alloc);

        const char *base = stream->base;
        const char *end  = base + stream->fsize;

        int count = 0;

        if (stream->fsize >= 1 && base[0] == '>') {
                stream->offs[count++] = 0;
        }

        const char *p = base;
        while ((p = (const char *)memchr(p, '\n', end - p)) != NULL) {
                p++; // skip to char next to '\n', (if present)
                if (p < end && *p == '>') {
                        if (count == stream->offs_alloc) {
                                stream->offs_alloc *= 2;
                                stream->offs = (size_t *)Realloc(stream->offs, stream->offs_alloc * sizeof(*stream->offs));
                        }
                        stream->offs[count++] = (size_t)(p - base);
                }
        }
        if (count == 0) {
                p7_Fail("%s:%d: no FASTA records in %s\n", __FILE__, __LINE__, filename);
        }

        if (count == stream->offs_alloc) { // room for the sentinel
                stream->offs_alloc += 1;
                stream->offs = (size_t *)Realloc(stream->offs, stream->offs_alloc * sizeof(*stream->offs));
        }
        stream->offs[count] = stream->fsize;

        stream->ntot = count;
        stream->curr = 0;

        DBG_TIME_END(index_time);

        return stream;
}

void closeSeqStream(seqStream_t *stream) {

        if (!stream) return;

        free(stream->file_name);

        if (stream->indexable) {
                Unmap_file(stream->base, stream->fsize); free(stream->offs);
        }
        if (stream->dbfp) {
                esl_sqfile_Close(stream->dbfp);
        }

        free(stream);

        return;
}

// Serial reader, for a sequence file that cannot be indexed: reads the next
// <buffer_size> sequences of <dbfp>, one after the other, into <seqs>.
// Sequences of length 0 are skipped. <*nread> gets how many were read and
// <*totlen> the sum of their lengths. Returns eslEOF once the end of the
// file is reached, eslOK otherwise; the caller takes care of going back to
// the beginning of the file.
static int load_seqs_ser(ESL_SQFILE *dbfp,
                         ESL_SQ **seqs,
                         int buffer_size,
                         int *nread,
                         long long *totlen) {

        int status = eslOK;
        int n = 0;
        long long len = 0;

        PUSH_RANGE(__func__, NVTX_PURPLE);

        while (n < buffer_size) {

                esl_sq_Reuse(seqs[n]);

                status = esl_sqio_Read(dbfp, seqs[n]);
                if (status != eslOK) break;
#if 0
                print_esl_sq(seqs[n]);
                exit(0);
#endif
                if (seqs[n]->n == 0) continue;

                len += seqs[n]->n;
                n++;
        }
        *nread  = n;
        *totlen = len;

        switch(status) {
                case eslEFORMAT:
                        p7_Fail("Parse failed (sequence file %s):\n%s\n",
                                dbfp->filename, esl_sqfile_GetErrorBuf(dbfp));
                        break;
                case eslEOF:
                case eslOK:
                        /* do nothing */
                        break;
                default:
                        p7_Fail("Unexpected error %d reading sequence file %s",
                                status, dbfp->filename);
        }

        POP_RANGE;

        return status;
}

// Parallel FASTA parse: same structure as load_hmms_par.  seqs[i] are the
// existing DIGITAL slots.  Each record is parsed (text) into a per-thread
// scratch, then esl_sq_Copy'd (text->digital) into seqs[i]. Returns the number
// of records in *nread and the total residue count in *totlen (for
// seq_buffer_concat).
static int load_seqs_par(seqStream_t *stream,
                         ESL_SQ **seqs,
                         int buffer_size,
                         int *nread,
                         long long *totlen) {

        PUSH_RANGE(__func__, NVTX_PURPLE);
        DBG_TIME_BEG(total);

        int start = stream->curr;

        nread[0]  = MIN(buffer_size, stream->ntot - start);

        if (nread[0] == 0) {
                totlen[0] = 0;
                POP_RANGE;
                return eslEOF;
        }

        int ntask = MAX_SEQ_READ_TASKS;
        if (ntask == 0) {
                ntask = MIN(nread[0], MAX_SEQ_TASKS_PER_THREAD*omp_get_max_threads());
        }
        ntask = MIN(ntask, nread[0]);

        stream->curr += nread[0];

        long long tl = 0;

        #pragma omp taskloop num_tasks(ntask) reduction(+:tl)
        for (int i = 0; i < nread[0]; i++) {

                int   rec = start+i;
                char *buf = stream->base + stream->offs[rec];
                int   len = stream->offs[rec+1] - stream->offs[rec];

                esl_sq_Reuse(seqs[i]);
                if (esl_sqio_Parse(buf, len, seqs[i], eslSQFILE_FASTA) != eslOK) {
                        p7_Fail("%s:%d: FASTA parse failed at record %d\n", __FILE__, __LINE__, rec);
                }
                tl += seqs[i]->n;
        }

        totlen[0] = tl;

        DBG_TIME_END(total);
        POP_RANGE;

        if (stream->curr >= stream->ntot) {
                stream->curr = 0;  // back to the first record, for the next pass over the file
                return eslEOF;
        }
        return eslOK;
}

static void reset_seq_stream(seqStream_t *stream) {

        // checked first: esl_sqfile_IsRewindable() reports TRUE for a FIFO,
        // so trusting it here would silently "rewind" a stream that in fact
        // stays at EOF, and the next pass would see no sequences at all.
        if (!seq_is_replayable(stream->file_name)) {
                p7_Fail("Sequence file %s can only be read once (it is stdin or a pipe), "
                        "but this search needs more than one pass over it.\n"
                        "Use a regular file instead.\n", stream->file_name);
        }

        // the stream is back at record 0, so the next read is not at EOF.
        stream->read_fully = 0;

        if (esl_sqfile_IsRewindable(stream->dbfp)) {
                if (esl_sqfile_Position(stream->dbfp, 0) != eslOK) {
                        p7_Fail("%s:%d: failure rewinding sequence file %s\n",
                                __FILE__, __LINE__, stream->file_name);
                }
                return;
        }

        esl_sqfile_Close(stream->dbfp);
        stream->dbfp = NULL;

        int status = (stream->abc != NULL)
                ? esl_sqfile_OpenDigital(stream->abc, stream->file_name, stream->format, stream->env, &stream->dbfp)
                : esl_sqfile_Open(                    stream->file_name, stream->format, stream->env, &stream->dbfp);

        if (status != eslOK) {
                p7_Fail("%s:%d: failed to re-open sequence file %s for another pass (status %d)\n",
                        __FILE__, __LINE__, stream->file_name, status);
        }
        return;
}

int readSeqStream(seqStream_t *stream,
                  int buf_len,
                  ESL_SQ **buf,
                  int *nread,
                  long long *totlen) {

        int status;

        if (!stream->indexable) {
                if (stream->read_fully) {
                        // this will fail in case of a non-rewindable/-reopenable
                        // stream is attempted to be reset (like stdin/pipes...)
                        reset_seq_stream(stream);
                }
                status = load_seqs_ser(stream->dbfp, buf, buf_len, nread, totlen);
                if (status == eslEOF) {
                        stream->read_fully = 1;
                }
        } else {
                status = load_seqs_par(stream, buf, buf_len, nread, totlen);
        }

        return status;
}
