# High performance OpenMP/CUDA implementations of hmmsearch and jackhmmer

This page contains parallel implementations of the ``hmmsearch`` and ``jackhmmer``
tools distributed with the hmmer suite (http://hmmer.org/). The codes take advantage of
OpenMP and CUDA to parallelize the computations on multi-core CPUs and the filtering
pipeline on multiple GPUs connected to the same machine.

The parallelization strategy is optimized for the **many-to-many** case[\*](#acknowledgments), i.e. when
processing **many** sequences in a db file against **many** HMMs/queries.
The filtering pipeline, consisting of the SSV/MSV, Bias, Viterbi, Forward and Backward
filters, is implemented in CUDA and runs on the GPUs.

This project provides two tools:

* an OpenMP/CUDA version of hmmsearch (for many-to-many use case)
* an OpenMP/CUDA version of jackhmmer (for many-to-many use case)

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or
> interacts with external materials. Those retrieved materials are not
> distributed with this software and are governed solely by separate terms,
> conditions and licenses. You are solely responsible for finding, reviewing and
> complying with all applicable terms, conditions, and licenses, and for
> verifying the security, integrity and suitability of any retrieved materials
> for your specific use case. This software is provided “AS IS”, without warranty
> of any kind. The author makes no representations or warranties regarding any
> retrieved materials, and assumes no liability for any losses, damages,
> liabilities or legal consequences from your use or inability to use this
> software or any retrieved materials. Use this software and the retrieved
> materials at your own risk.

The files in this repo can be added to the hmmer-3.4 distribution tree and compiled
with the following instructions:

<PRE>
// download and compile hmmer-3.4
$ wget https://eddylab.org/software/hmmer/hmmer-3.4.tar.gz # download hmmer-3.4 from hmmer.org
$ sha256sum hmmer-3.4.tar.gz # checksum must match:
                             # ca70d94fd0cf271bd7063423aabb116d42de533117343a9b27a65c17ff06fbf3
$ tar xvfz ./hmmer-3.4.tar.gz
$ cd hmmer-3.4
$ ./configure && make

// clone this repository and copy it into the hmmer tree
$ git clone https://github.com/NVIDIA/cu_hpc_hmmer
$ cp -r ./cu_hpc_hmmer/* ./src
$ cd src
$ vi Makefile.cuda # adjust CUDA_HOME, SMS (GPU compute capability) and compiler options
$ make -f Makefile.cuda
</PRE>

Note: the CUDA build links against NVML (``-lnvidia-ml``), so the NVIDIA
driver's ``libnvidia-ml`` must be present at link time.

The ``make`` command should produce two binaries:

* **cu_hpc_hmmsearch**: OpenMP/CUDA version of hmmsearch
* **cu_hpc_jackhmmer**: OpenMP/CUDA version of jackhmmer

Please note that the GPU versions can produce results that have differences
with respect to the original versions.  Since some of the filtering kernels use
floating point arithmetic, the different algorithms implemented in CUDA and the
different compiler used to generate the code can lead to results slightly
different than those obtained on the CPU. These differences are small: the GPU
output validates against the CPU/reference output within a numeric tolerance
(see ``run_parallel_hmms.sh`` and ``compare_jackhmmer.py`` in the Scripts
section).

## Software requirements

* **CUDA**: any recent version of the CUDA Toolkit can compile and run the
  code. On Rubin GPUs and on some Blackwell GPUs the kernels can use the 2xALU
  instructions, which operate on four 8-bit (and two 16-bit) values packed in
  one 32-bit register. They require a family-specific target in ``SMS`` and a
  recent enough CUDA Toolkit:

  * family 12.y with y>=0 (Blackwell, for example ``120f`` or ``121f``): CUDA
    13.2 or later;
  * family 10.x with x>=7 (Rubin, for example ``107f``): CUDA 13.4 or later.

  With an older toolkit or a different target the code falls back to standard
  instructions. When the 2xALU instructions are used, the compiler confirms it
  during the build with messages such as
  ``Using max.u8x4 ptx instruction for SSV/MSV kernel``.

  The compute capability of each GPU is listed at
  https://developer.nvidia.com/cuda/gpus, to quickly verify whether a GPU is
  supported.

* **OpenMP**: a C compiler supporting OpenMP 5.0 (for example GCC 12 or later).
  The ``affinity`` clause of the ``task`` directive is used as a location hint,
  to run each task close to the memory it works on.


## Usage

In addition to the hmmsearch/jackhmmer options, ``cu_hpc_hmmsearch`` and
``cu_hpc_jackhmmer`` also accept the following options.

For both binaries:

<PRE>
--cpu NUM_THREADS
	Sets the number of OpenMP threads to use (must be >= 1). If this option
	is not specified, the number of threads is read from the env var OMP_NUM_THREADS,
	if defined.
	If the number of OpenMP threads specified is less than NUM_GPUS*NUM_STREAMS
	(see below) then it is automatically increased to NUM_GPUS*NUM_STREAMS.
	Default: 1.

--seq_buffer BUF_SIZE
	Sets the size of the sequence buffer (must be >= 1).
	Default: 200000.
</PRE>

For ``cu_hpc_hmmsearch``:

<PRE>
--hmm_buffer BUF_SIZE
	Sets the size of the model buffer (must be >= 1).
	Default: 500.
	Note: a plain-ASCII HMM file is memory-mapped and indexed, and
	all its models are read in a single parallel load, so this
	option is ignored. It applies only to inputs that cannot be
	indexed: binary/pressed .h3m files and compressed .gz files.
</PRE>

For ``cu_hpc_jackhmmer``:

<PRE>
--qry_buffer BUF_SIZE
	Sets the size of the query buffer (must be >= 1).
	Default: 500.
</PRE>

Also for both binaries:

<PRE>
--gpu DEV_ID
	Specifies the GPU to use.
	Default: 0.

--ngpu NUM_GPUS
	Specifies the number of GPUs to use starting from the device specified
        with the --gpu option.
	Default: 1.

--gpu-list CSV_LIST
	Explicit, ordered list of GPUs to use (e.g. "0,2,5"). When set it
	overrides --gpu/--ngpu; the GPUs are used in the listed order.
	Default: unset.

--nstream NUM_STREAMS
	Specifies the number of streams to use per GPU.
	Default: 6.

--sortseq
	Specifies whether to sort the sequences in the seqs buffers before processing.
	Using this option typically results in greater performance for large runs.
	Default: off.

-v
	Displays information about the run on the standard output.
	Default: off.
</PRE>


## Scripts

The ``scripts`` directory contains helpers to run the tools across all the NUMA
nodes / GPUs of a machine and to validate their output.

### run_parallel_hmms.sh - multi-node cu_hpc_hmmsearch launcher

<PRE>
$ ./scripts/run_parallel_hmms.sh &lt;HMM_FILE&gt; &lt;SEQ_FILE&gt; [&lt;CHUNK_OFF&gt; &lt;CHUNK_SIZE&gt;]
</PRE>

Runs one ``cu_hpc_hmmsearch`` instance per NUMA node, each bound to its node
(``numactl --cpunodebind/--membind``) and driving the GPU(s) local to that
node. It discovers the NUMA nodes and GPUs and detects whether an NVIDIA MPS
server with MLO partitioning is running (``nvidia-cuda-mps-control``) - if so it
runs one instance per GPU partition; it splits the HMM file into one part per
node and hands each instance its part (via ``--gpu-list``) against the full
sequence DB; it writes per-instance results to ``data_proc_<host>_<i>.out`` and
stdout to ``out_proc_<host>_<i>.out`` (``<host>`` is ``hostname -s``, so that
runs on hosts sharing a filesystem do not overwrite each other's files); it
optionally validates the merged output (concatenated in numeric node order)
against a reference output with an external validation script (set
``VALIDATION_SCRIPT`` and ``REFERENCE_OUTPUT``); and it removes the split files on
exit. Tunables at the top of the script: ``SEQBUF_LEN`` (600000), ``HMMBUF_LEN``
(2048), ``N_STREAM`` (8), and ``OMP_PLACES``/``OMP_PROC_BIND``. Each instance
runs one OpenMP thread per hardware thread of its node plus one extra thread
per CUDA stream it drives (GPUs on the node times ``N_STREAM``).

The optional ``CHUNK_OFF`` and ``CHUNK_SIZE`` restrict the run to the models in
the byte range [``CHUNK_OFF``, ``CHUNK_OFF+CHUNK_SIZE``) of the HMM file, which
must start on a model header (a line beginning with ``HMMER``); that range is
then split across the NUMA nodes as above. They are meant to be set by
``run_multihost_hmms.sh``. Output validation is skipped for a chunk, since its
hits are only a part of the reference.

### run_multihost_hmms.sh - multi-host cu_hpc_hmmsearch launcher

<PRE>
$ ./scripts/run_multihost_hmms.sh &lt;HMM_FILE&gt; &lt;SEQ_FILE&gt;
</PRE>

Spreads one search over several machines (e.g. a set of DGX Sparks). It splits
the HMM file into one chunk per host, with as equal a number of models as
possible, and runs ``run_parallel_hmms.sh`` on every host with its chunk's byte
offset and size, against the full sequence DB. The host it is started from runs
its chunk directly, the others through ``ssh``. It waits for all hosts, reports
the ones that failed and exits with a non-zero status if any did. The hosts are
listed in the ``HOSTS`` array at the top of the script.

Requirements:
- every host must reach the others with key-based ``ssh`` (no password
  prompt; the script uses ``ssh -o BatchMode=yes``);
- every host must have the same directory tree at the same paths: the
  directory the script is started from, with ``cu_hpc_hmmsearch`` in it, the
  ``scripts`` directory, the HMM file and the sequence file. The HMM file must
  be byte-identical on all hosts, since the chunk offsets are computed on the
  starting host's copy (compare with ``md5sum``).

Each host's standard output (that of its ``run_parallel_hmms.sh``) goes to
``multihost_<i>_<host>.out`` on the starting host. The search results stay on
each host, in ``data_proc_<host>_<i>.out`` of that host's working directory; the
host name in the file names keeps them apart when the hosts share a
filesystem. To validate a multi-host run, collect the hosts' result files and
concatenate them in host order (the order of ``HOSTS``).

Ctrl+C stops the runs on all hosts: the script sends ``SIGTERM`` to each host's
``run_parallel_hmms.sh`` (on remote hosts, to its whole process group, so that
``cu_hpc_hmmsearch`` receives it too), lets their cleanup remove the temporary
files, and waits for them to finish. A second Ctrl+C exits without waiting.

### run_parallel_jack.sh - multi-node cu_hpc_jackhmmer launcher

<PRE>
$ ./scripts/run_parallel_jack.sh &lt;QRY_FILE&gt; &lt;SEQ_FILE&gt;
</PRE>

The jackhmmer analogue: same NUMA/MPS discovery and per-node binding, but it
splits the query file (round-robin) into one part per node and runs one
``cu_hpc_jackhmmer`` per node against the full sequence DB. Tunables:
``SEQBUF_LEN`` (600000), ``QRYBUF_LEN`` (128), ``N_STREAM`` (8, halved under MPS).
As for hmmsearch, each instance runs one extra thread per CUDA stream it drives
(GPUs on the node times ``N_STREAM``) beyond the node's hardware threads.

### compare_jackhmmer.py - tolerant output comparison

<PRE>
$ ./scripts/compare_jackhmmer.py [--details] &lt;output_A&gt; &lt;output_B&gt;
</PRE>

Compares two ``jackhmmer -o`` outputs query-by-query and round-by-round with a
numeric tolerance, so the small floating-point differences between the CPU and
GPU pipelines are not flagged. Cosmetic content (headers, timings, option lines,
domain annotation, alignments) is ignored, so runs with or without ``--noali``
compare equally. Prints a summary by default; ``--details`` lists every
mismatch.


## Performance results

> **NOTICE AND DISCLAIMER:** This software automatically retrieves, accesses or
> interacts with external materials. Those retrieved materials are not
> distributed with this software and are governed solely by separate terms,
> conditions and licenses. You are solely responsible for finding, reviewing and
> complying with all applicable terms, conditions, and licenses, and for
> verifying the security, integrity and suitability of any retrieved materials
> for your specific use case. This software is provided “AS IS”, without warranty
> of any kind. The author makes no representations or warranties regarding any
> retrieved materials, and assumes no liability for any losses, damages,
> liabilities or legal consequences from your use or inability to use this
> software or any retrieved materials. Use this software and the retrieved
> materials at your own risk.

The input files used in the runs are the Pfam release 33.0 available at:

http://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam33.0/Pfam-A.hmm.gz

and the Swiss-Prot protein sequence database provided by the European
Bioinformatics Institute (update from January 2020) available at:

https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-2020_01/knowledgebase/uniprot_sprot-only2020_01.tar.gz

Please note that the work is split between two processors: the filtering steps
of the pipeline, which are the most time consuming part, run on the GPUs, while
the remaining part (the domain definition) runs on the CPUs. The overall
performance therefore depends on the relative computational power of the two.
Since the two parts run in overlap, the CPUs should ideally be fast enough to
keep up with the GPUs, so that the CPU part does not extend the run beyond the
time the GPUs need for the filtering.

For this reason it is recommended to **run on machines with a high number of
CPU cores**.

### DGX Spark, Vera/Rubin and Xeon 8480C/H100

The following runs use ``uniprot_sprot.fasta`` as the database file (561,911
sequences) and ``Pfam-A.hmm`` (18,197 models) as the HMM file. For jackhmmer, the
first 1,024 sequences from ``uniprot_sprot.fasta`` are used as the query file.

The benchmarks were performed on two systems with NVIDIA Arm CPUs, both supporting
128 bit SVE2, and on a system with Intel Xeon CPUs.
Since the HMM file is stored in plain ASCII format, the entire model set is
loaded in a single parallel read, and the ``--hmm_buffer`` option is ignored. For
each machine, results are reported both for a direct single node invocation and
for the per NUMA node launcher scripts (``scripts/run_parallel_hmms.sh`` and
``scripts/run_parallel_jack.sh``).

#### DGX Spark (GB10)

NVIDIA GB10 Grace Blackwell superchip: a 20-core Arm CPU (10x Cortex-X925 + 10x
Cortex-A725, 128-bit SVE2) and one Blackwell GPU with 128GB of unified LPDDR5X
memory shared between the CPU and GPU.

On a DGX Spark, the best performance was found using 25% more threads than cores.

**cu_hpc_hmmsearch (direct):**
<PRE>
$ time ./cu_hpc_hmmsearch -v --cpu 28 --gpu-list 0 --nstream 8 --sortseq --seq_buffer 600000 --hmm_buffer 2048 -o result.out --noali /path/to/data/Pfam-A.hmm /path/to/data/uniprot_sprot.fasta

Using GPU(s):
         0 (NVIDIA GB10, 48 SMs, 1536 th/SM max, CC 12.1, ECC off)

Streams:
             total: 8
        per device: 8

Running with:
        openmp threads: 28 (unpinned, places: "", bind: "false")
        (for best performance on a multi-socket machine try
        running with OMP_PLACES=sockets OMP_PROC_BIND=close)
        dynamic workload splitting, min buf size: 1
        initial alloc size for seqlens: 360
        sequence buffers sort: on
        seq records: 561911 (indexable, single parallel load)
        seq buffer length: 561912
        hmm records: 18197 (indexable, single parallel load)
        hmm buffer length: 18198

Setup done, starting processing...

models processed:  18197

Total      setup time:     3.48 secs
Total processing time:   234.34 secs
Total    cleanup time:     2.49 secs
244.980 secs
</PRE>

**cu_hpc_hmmsearch (via run_parallel_hmms.sh):**
<PRE>
$ ./run_parallel_hmms.sh /path/to/data/Pfam-A.hmm /path/to/data/uniprot_sprot.fasta
Splitting input hmm file (1.4GB) in 1 part(s)...
        /path/to/data/Pfam-A.hmm (1.4GB)
...done in 0.00 secs

Found 1 numa node(s):
        node 0: 20 cores, 1 threads/core, 1 GPUs

Launching 1 cu_hpc_hmmsearch process(es) with OMP_PLACES="sockets", OMP_PROC_BIND="spread"...
        proc 0: numa node 0, 20+8 threads, gpus '0', 8 streams/gpu, pid 2354772
...done

Waiting for pid(s): 2354772...done in 244.93 secs

Output files:
        /path/to/output/data_proc_0.out (1.3GB)
</PRE>

**cu_hpc_jackhmmer (direct):**
<PRE>
$ time ./cu_hpc_jackhmmer --cpu 28 -v --gpu 0 --ngpu 1 --nstream 8 --sortseq --seq_buffer 600000 --qry_buffer 128 --noali -o result.out /path/to/data/uniprot_sprot_X1024.fasta /path/to/data/uniprot_sprot.fasta

Using GPU(s):
         0 (NVIDIA GB10, 48 SMs, 1536 th/SM max, CC 12.1, ECC off)

Streams:
             total: 8
        per device: 8

Running with:
        openmp threads: 28 (unpinned, places: "", bind: "false")
        (for best performance on a multi-socket machine try
        running with OMP_PLACES=sockets OMP_PROC_BIND=close)
        dynamic workload splitting, min buf size: 1
        initial alloc size for seqlens: 360
        sequence buffers sort: on
        query records: 1024 (indexable, single parallel load)
        query buffer length: 1025
        dbase records: 561911 (indexable, single parallel load)
        dbase buffer length: 561912
        maximum no. of iterations for convergence: 5

queries processed:   1024

Total      setup time:     1.91 secs
Total processing time:   363.09 secs
Total    cleanup time:     2.98 secs
374.034 secs
</PRE>

**cu_hpc_jackhmmer (via run_parallel_jack.sh):**
<PRE>
$ ./run_parallel_jack.sh /path/to/data/uniprot_sprot_X1024.fasta /path/to/data/uniprot_sprot.fasta
Splitting input query file (423KB) in 1 part(s)...
        /path/to/data/uniprot_sprot_X1024.fasta (423KB)
...done in 0.02 secs

Found 1 numa node(s):
        node 0: 20 cores, 1 threads/core, 1 GPUs

Launching 1 cu_hpc_jackhmmer process(es) with OMP_PLACES="", OMP_PROC_BIND=""...
        proc 0: numa node 0, 20+8 threads, gpus '0', 8 streams/gpu, pid 2381982
...done

Waiting for pid(s): 2381982...done in 374.40 secs

Output files:
        /path/to/output/data_proc_0.out (1.5GB)
</PRE>

The DGX Spark has a single NUMA node and a single GPU, so
``run_parallel_hmms.sh`` / ``run_parallel_jack.sh`` split the input in one part
and launch a single process: the "parallel" run is therefore effectively the
direct run. ``cu_hpc_hmmsearch`` takes 245.0 s directly vs 244.9 s through the
launcher, and ``cu_hpc_jackhmmer`` 374.0 s vs 374.4 s — differences within
run-to-run noise. On this machine the launcher buys no parallelism (there is
nothing to fan out across).

#### Vera / Rubin

NVIDIA Vera-Rubin system: dual-socket, NVIDIA's second-generation custom
Arm-compatible CPU (Armv9.2 compatible), featuring 88 custom Olympus cores and
supporting 176 threads via spatial multithreading, paired with 4 Rubin GPUs.
The CPUs are equipped with 1.5TB of LPDDR5X memory and each GPU with 288GB of
HBM4 memory.

**cu_hpc_hmmsearch (direct):**
<PRE>
$ time env OMP_PLACES=sockets OMP_PROC_BIND=spread ./cu_hpc_hmmsearch -v --cpu $((2*176)) --gpu 0 --ngpu 4 --nstream 6 --sortseq --seq_buffer 600000 --hmm_buffer 4096 -o result.out --noali /path/to/data/Pfam-A.hmm /path/to/data/uniprot_sprot.fasta

Using GPU(s):
         0 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)
         1 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)
         2 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)
         3 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)

Streams:
             total: 24
        per device: 6

Running with:
        openmp threads: 352 (pinned, places: "sockets", bind: "spread")
        dynamic workload splitting, min buf size: 1
        initial alloc size for seqlens: 360
        sequence buffers sort: on
        seq records: 561911 (indexable, single parallel load)
        seq buffer length: 561912
        hmm records: 18197 (indexable, single parallel load)
        hmm buffer length: 18198

Setup done, starting processing...

models processed:  18197

Total      setup time:     1.64 secs
Total processing time:    18.34 secs
Total    cleanup time:     1.75 secs
24.515 secs
</PRE>

**cu_hpc_hmmsearch (via run_parallel_hmms.sh):**
<PRE>
$ ./run_parallel_hmms.sh /path/to/data/Pfam-A.hmm /path/to/data/uniprot_sprot.fasta
Splitting input hmm file (1.4GB) in 2 part(s)...
        /path/to/temp/Pfam-A_0.hmm (694MB)
        /path/to/temp/Pfam-A_1.hmm (694MB)
...done in 0.13 secs

Found 2 numa node(s):
        node 0: 88 cores, 2 threads/core, 2 GPUs
        node 1: 88 cores, 2 threads/core, 2 GPUs

Launching 2 cu_hpc_hmmsearch process(es) with OMP_PLACES="sockets", OMP_PROC_BIND="spread"...
        proc 0: numa node 0, 176+0 threads, gpus '0,1', 6 streams/gpu, pid 1058810
        proc 1: numa node 1, 176+0 threads, gpus '2,3', 6 streams/gpu, pid 1058822
...done

Waiting for pid(s): 1058810 1058822...done in 22.70 secs

Output files:
        /path/to/output/data_proc_0.out (524MB)
        /path/to/output/data_proc_1.out (735MB)

Removing temporary files:
        /path/to/temp/Pfam-A_0.hmm
        /path/to/temp/Pfam-A_1.hmm
</PRE>

**cu_hpc_jackhmmer (direct):**
<PRE>
$ time env OMP_PLACES=sockets OMP_PROC_BIND=spread ./cu_hpc_jackhmmer --cpu $((176*2)) -v --gpu 0 --ngpu 4 --nstream 6 --sortseq -o result.out  --seq_buffer 600000 --qry_buffer 128 --noali /path/to/data/uniprot_sprot_X1024.fasta /path/to/data/uniprot_sprot.fasta

Using GPU(s):
         0 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)
         1 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)
         2 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)
         3 (NVIDIA Graphics Device, 212 SMs, 1024 th/SM max, CC 10.7, ECC on)

Streams:
             total: 24
        per device: 6

Running with:
        openmp threads: 352 (pinned, places: "sockets", bind: "spread")
        dynamic workload splitting, min buf size: 1
        initial alloc size for seqlens: 360
        sequence buffers sort: on
        query records: 1024 (indexable, single parallel load)
        query buffer length: 1025
        dbase records: 561911 (indexable, single parallel load)
        dbase buffer length: 561912
        maximum no. of iterations for convergence: 5

queries processed:   1024

Total      setup time:     1.17 secs
Total processing time:    32.56 secs
Total    cleanup time:     1.10 secs
37.722 secs
</PRE>

**cu_hpc_jackhmmer (via run_parallel_jack.sh):**
<PRE>
$ ./run_parallel_jack.sh /path/to/data/uniprot_sprot_X1024.fasta /path/to/data/uniprot_sprot.fasta
Splitting input query file (423KB) in 2 part(s)...
        /path/to/temp/uniprot_sprot_X1024_0.fasta (212KB)
        /path/to/temp/uniprot_sprot_X1024_1.fasta (211KB)
...done in 0.10 secs

Found 2 numa node(s):
        node 0: 88 cores, 2 threads/core, 2 GPUs
        node 1: 88 cores, 2 threads/core, 2 GPUs

Launching 2 cu_hpc_jackhmmer process(es) with OMP_PLACES="sockets", OMP_PROC_BIND="spread"...
        proc 0: numa node 0, 176+0 threads, gpus '0,1', 6 streams/gpu, pid 1060131
        proc 1: numa node 1, 176+0 threads, gpus '2,3', 6 streams/gpu, pid 1060143
...done

Waiting for pid(s): 1060131 1060143...done in 35.54 secs

Output files:
        /path/to/output/data_proc_0.out (779MB)
        /path/to/output/data_proc_1.out (742MB)

</PRE>

The Vera-Rubin node is dual-socket (2 NUMA nodes, 2 Rubin GPUs each). The direct
run drives all four GPUs from a single process spanning both sockets; the
launcher instead runs one NUMA-bound process per socket, each using only its two
local GPUs, avoiding cross-socket memory and GPU traffic. With earlier code that
per-socket split was worth ~1.3-1.4x, because the single cross-socket process also
paid a serial I/O tax -- reading the inputs and flushing the outputs -- that the
two launcher processes effectively parallelized.

That gap has now largely closed: ``cu_hpc_hmmsearch`` 24.5 s direct vs 22.7 s
launcher (**~1.08x**) and ``cu_hpc_jackhmmer`` 37.7 s vs 35.5 s (**~1.06x**),
within a few percent of run-to-run noise. Two things account for it. First, input
and output file I/O are now parallel and overlapped with compute (and served from
Lustre), so the direct run's formerly serial setup/output phases -- its main
disadvantage -- shrink to near zero (hmmsearch cleanup alone fell from ~6 s to
~2 s; its processing is GPU-bound and already config-independent). Second, for
jackhmmer the per-iteration compute now fills the single process's thread pool
better, dropping its processing time to near the launcher's. What remains is a
small residual cross-socket coordination cost, hence the launcher's slight edge.

#### Xeon 8480C / H100

This system is a dual socket Intel Xeon Platinum 8480C with 56 cores/socket,
2 threads/core and a total of 8 NVIDIA H100 80GB HBM3 connected to the two sockets.

**cu_hpc_hmmsearch (direct):**
<PRE>
$ time env OMP_PLACES=sockets OMP_PROC_BIND=spread ./cu_hpc_hmmsearch -v --cpu $((224 + 8*8)) --gpu 0 --ngpu 8 --nstream 8 --sortseq --seq_buffer 600000 --hmm_buffer 4096 -o result.out --noali /path/to/data/Pfam-A.hmm /path/to/data/uniprot_sprot.fasta

Using GPU(s):
         0 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         1 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         2 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         3 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         4 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         5 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         6 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         7 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)

Streams:
             total: 64
        per device: 8

Running with:
        openmp threads: 288 (pinned, places: "sockets", bind: "spread")
        dynamic workload splitting, min buf size: 1
        initial alloc size for seqlens: 360
        sequence buffers sort: on
        seq records: 561911 (indexable, single parallel load)
        seq buffer length: 561912
        hmm records: 18197 (indexable, single parallel load)
        hmm buffer length: 18198

Setup done, starting processing...

models processed:  18197

Total      setup time:    13.19 secs
Total processing time:    45.62 secs
Total    cleanup time:     3.84 secs
71.448 secs
</PRE>

**cu_hpc_hmmsearch (via run_parallel_hmms.sh):**
<PRE>
$ ./run_parallel_hmms.sh /path/to/data/Pfam-A.hmm /path/to/data/uniprot_sprot.fasta
Splitting input hmm file (1.4GB) in 2 part(s)...
        /path/to/temp/Pfam-A_0.hmm (696MB)
        /path/to/temp/Pfam-A_1.hmm (692MB)
...done in 0.55 secs

Found 2 numa node(s):
        node 0: 56 cores, 2 threads/core, 4 GPUs
        node 1: 56 cores, 2 threads/core, 4 GPUs

Launching 2 cu_hpc_hmmsearch process(es) with OMP_PLACES="sockets", OMP_PROC_BIND="spread"...
        proc 0: numa node 0, 112+32 threads, gpus '0,1,2,3', 8 streams/gpu, pid 361346
        proc 1: numa node 1, 112+32 threads, gpus '4,5,6,7', 8 streams/gpu, pid 361358
...done

Waiting for pid(s): 361346 361358...done in 62.52 secs

Output files:
        /path/to/output/data_proc_0.out (534MB)
        /path/to/output/data_proc_1.out (725MB)

Removing temporary files:
        /path/to/temp/Pfam-A_0.hmm
        /path/to/temp/Pfam-A_1.hmm
</PRE>

**cu_hpc_jackhmmer (direct):**
<PRE>
$ time env OMP_PLACES=sockets OMP_PROC_BIND=spread ./cu_hpc_jackhmmer --cpu $((224+8*8)) -v --gpu 0 --ngpu 8 --nstream 8 --sortseq --seq_buffer 600000 --qry_buffer 128 --noali -o result.gpu /path/to/data/uniprot_sprot_X1024.fasta /path/to/data/uniprot_sprot.fasta

Using GPU(s):
         0 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         1 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         2 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         3 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         4 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         5 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         6 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)
         7 (NVIDIA H100 80GB HBM3, 132 SMs, 2048 th/SM max, CC 9.0, ECC on)

Streams:
             total: 64
        per device: 8

Running with:
        openmp threads: 288 (pinned, places: "sockets", bind: "spread")
        dynamic workload splitting, min buf size: 1
        initial alloc size for seqlens: 360
        sequence buffers sort: on
        query records: 1024 (indexable, single parallel load)
        query buffer length: 1025
        dbase records: 561911 (indexable, single parallel load)
        dbase buffer length: 561912
        maximum no. of iterations for convergence: 5

queries processed:   1024

Total      setup time:    12.54 secs
Total processing time:    80.38 secs
Total    cleanup time:     3.84 secs
105.874 secs
</PRE>

**cu_hpc_jackhmmer (via run_parallel_jack.sh):**
<PRE>
$ ./run_parallel_jack.sh /path/to/data/uniprot_sprot_X1024.fasta /path/to/data/uniprot_sprot.fasta
Splitting input query file (423KB) in 2 part(s)...
        /path/to/temp/uniprot_sprot_X1024_0.fasta (212KB)
        /path/to/temp/uniprot_sprot_X1024_1.fasta (211KB)
...done in 0.02 secs

Found 2 numa node(s):
        node 0: 56 cores, 2 threads/core, 4 GPUs
        node 1: 56 cores, 2 threads/core, 4 GPUs

Launching 2 cu_hpc_jackhmmer process(es) with OMP_PLACES="sockets", OMP_PROC_BIND="spread"...
        proc 0: numa node 0, 112+32 threads, gpus '0,1,2,3', 8 streams/gpu, pid 3348718
        proc 1: numa node 1, 112+32 threads, gpus '4,5,6,7', 8 streams/gpu, pid 3348730
...done

Waiting for pid(s): 3348718 3348730...done in 96.12 secs

Output files:
        /path/to/output/data_proc_0.out (779MB)
        /path/to/output/data_proc_1.out (742MB)
</PRE>


## Acknowledgments

\* The parallelization strategy for the many-to-many case is based on the one of
``hpc_hmmsearch``, a CPU-only high performance OpenMP version of hmmsearch developed
by William Arndt (available at https://github.com/Larofeticus/hpc_hmmsearch).

## License

cu_hpc_hmmer is released under the BSD 3-Clause License, see the [LICENSE](LICENSE)
file. It is built inside the HMMER source tree and includes code derived from HMMER
and Easel; their copyright notices and license terms are reproduced in the
[NOTICE](NOTICE) file. To report a security vulnerability, please follow the
instructions in [SECURITY.md](SECURITY.md).

## Contributing

This project is not currently accepting external contributions.

## Contacts

For comments, questions or anything related, please write to Mauro Bisson at &lt;maurob@nvidia.com&gt;
