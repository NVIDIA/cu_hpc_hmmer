#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


# Split HMM files will be created here.
# These files can be quite large, so it is
# advisable to use a high performance filesystem
# for this directory.
TEMP_DIR="${TMPDIR:-/tmp}"

# cu_hpc_hmmsearch output files' location and prefix,
# defualts to invocation dir.
OUTDATA_DIR="."
OUTFILE_PREFIX="${OUTDATA_DIR}/data_proc_$(hostname -s)_"

# Path to the valudation directory (script + data), if available.
# If provided, it will be used to validate the output.
VALIDATION_DIR=""
VALIDATION_SCRIPT="" # ${VALIDATION_DIR}/scripts/compare_hmmsearch.py"
REFERENCE_OUTPUT=""  # ${VALIDATION_DIR}/data/reference_output.txt"

# Prefix for the file names used to redirect
# the standard output of each cu_hpc_hmmsearch instance.
# These files will be created in the directory
# from which this script is invoked.
STDOUTF_PREFIX="out_proc_$(hostname -s)_"

# Size of cu_hpc_hmmsearch sequences buffer
SEQBUF_LEN=600000

# Size of cu_hpc_hmmsearch models buffer
HMMBUF_LEN=2048

# number of CUDA streams per GPU
N_STREAM=8

export OMP_PLACES=sockets
export OMP_PROC_BIND=spread

#
# no need to modify variables below this line
#

HMM_FILE="$1"
SEQ_FILE="$2"

# optional byte range of HMM_FILE to process (set by run_multihost_hmms.sh);
# when given, only the models inside [CHUNK_OFF, CHUNK_OFF+CHUNK_SIZE) are used
CHUNK_OFF="$3"
CHUNK_SIZE="$4"

USE_MLO_PART="0"

# per-run subdirectory of TEMP_DIR holding the split parts, so that concurrent
# runs on the same HMM file don't write the same part file names
PART_DIR=""

declare -a HMM_PARTS
declare -a PIDS

function cleanup {
        if [[ ${#PIDS[@]} -gt 0 ]]; then
                # PIDS are the "( time ... ) &" subshells; killing them does not
                # stop their child cu_hpc_hmmsearch (numactl exec's into it), so
                # signal the children too. A Ctrl+C typed in a terminal reaches
                # them directly, but a SIGTERM sent over ssh does not
                pkill -TERM -P "$(IFS=,; echo "${PIDS[*]}")" 2>/dev/null
                kill "${PIDS[@]}" 2>/dev/null
        fi
        rm "${OUTFILE_PREFIX}"*.out "${STDOUTF_PREFIX}"*.out &> /dev/null

        if [[ -n "$PART_DIR" ]]; then
                rm -rf "$PART_DIR" &> /dev/null
        fi

        echo -e "\nCleanup complete. Exiting."
        exit 1
}

trap cleanup SIGINT SIGTERM

function file_size {
        stat -c "%s" "$1"
}

function file_hsize {
        numfmt --to=iec --suffix=B $(file_size "$1")
}

function split_hmm_file_size {

        local FNAME="$1"
        local N_SPLIT="$2"

        HMM_PARTS=()

        if [[ "$N_SPLIT" -lt 1 ]]; then
                echo "Error: invalid number of parts requested ($N_SPLIT)" >&2
                return 1
        fi

        # if splitting into 1 part, just return the original file
        if [[ "$N_SPLIT" -eq 1 ]]; then
                HMM_PARTS=("$FNAME")
                return 0
        fi

        local FSIZE=$(file_size "$1")

        local FSIZE_DIV=$((FSIZE / N_SPLIT))
        local FSIZE_MOD=$((FSIZE % N_SPLIT))

        #echo "$FSIZE $FSIZE_DIV $FSIZE_MOD"

        local START_OFF[0]="0"

        for((i=1;i<N_SPLIT;i++)); do

                SEARCH_OFF=$(( i*FSIZE_DIV + (i < FSIZE_MOD ? i : FSIZE_MOD) ))

                # tail -c +OFF expect a 1-based offset and grep prints a 0-based one
                FOUND_OFF=$(tail -c +$((SEARCH_OFF+1)) "$FNAME" | grep -b -m 1 "^HMMER" | cut -d: -f 1)

                # if grep fails to find a header, abort safely
                if [[ -z "$FOUND_OFF" ]]; then
                        echo "Error: could not find '^HMMER' boundary near byte $SEARCH_OFF in $FNAME" >&2
                        exit 1
                fi

                START_OFF[i]=$((SEARCH_OFF + FOUND_OFF))
        done
        START_OFF[N_SPLIT]=$FSIZE

        local FNAME_PFIX="$(basename "${FNAME}")"
        FNAME_PFIX="${FNAME_PFIX%.hmm}"

        local -a COPY_PIDS

        local SIZE
        local PART_FILE

        for((i=0;i<N_SPLIT;i++)); do

                #printf "begin offsets for part %2d: %10d\n" $i ${START_OFF[$i]}

                SIZE=$((START_OFF[i+1] - START_OFF[i]))

                PART_FILE="$PART_DIR/${FNAME_PFIX}_$i.hmm"

                (dd if="$FNAME" of="$PART_FILE"     \
                 bs=4M iflag=skip_bytes,count_bytes \
                 skip="${START_OFF[$i]}"            \
                 count="$SIZE"                      \
                 status=none) &

                COPY_PIDS+=("$!")

                HMM_PARTS+=("$PART_FILE")
        done
        
        #wait "${COPY_PIDS[@]}"

        # wait on the whole array reports only the LAST pid's status, so check
        # each copy: a part truncated by a full filesystem would otherwise go
        # unnoticed and silently produce incomplete results
        local RC=0
        local PID
        for PID in "${COPY_PIDS[@]}"; do
                wait "$PID" || RC=1
        done

        if [[ $RC -ne 0 ]]; then
                echo "Error: dd failed while splitting '$FNAME' into '$PART_DIR'" >&2
                return 1
        fi

        return 0
}

# split_hmm_file <hmm file> <n parts>
#
# Splits <hmm file> into <n parts> parts holding as close to an equal NUMBER OF
# MODELS as possible, and returns their paths in the global HMM_PARTS array.
#
# Splitting by model count rather than by byte size costs one full scan of the
# file to locate the model offsets, but it guarantees every part is non-empty:
# byte-size splitting can place two consecutive split points inside the same
# model, which collapses them onto the same following header and yields a part
# with no models at all.
#
# Returns 0 on success and 1 on any failure; the caller MUST check the status.
# (Returning rather than exiting matters: were this called from a command
# substitution, an exit here would only terminate the subshell.)
function split_hmm_file {

        local FNAME="$1"
        local N_SPLIT="$2"

        HMM_PARTS=()

        if [[ "$N_SPLIT" -lt 1 ]]; then
                echo "Error: invalid number of parts requested ($N_SPLIT)" >&2
                return 1
        fi

        # if splitting into 1 part, just use the original file
        # (unless restricted to a chunk, which must still be extracted)
        if [[ "$N_SPLIT" -eq 1 && -z "$CHUNK_SIZE" ]]; then
                HMM_PARTS=("$FNAME")
                return 0
        fi

        # byte range to split: the chunk if one was passed, else the whole file
        local CHUNK_BEG="${CHUNK_OFF:-0}"
        local CHUNK_END
        if [[ -n "$CHUNK_SIZE" ]]; then
                CHUNK_END=$((CHUNK_BEG + CHUNK_SIZE))
        else
                CHUNK_END=$(file_size "$FNAME")
        fi

        # Pressed/binary HMM files cannot be split by byte range (they carry a
        # binary header and separate .h3i/.h3f/.h3p companions). They must be
        # rejected explicitly: grep reports no matches at all on input holding
        # NUL bytes, so a .h3m would otherwise look like a 0-model file.
        # Plain-ASCII save files start with "HMMER" (cf. hmm_is_indexable() in
        # hpc_stream.c). A chunk must likewise start on a model header.
        if [[ "$(tail -c +$((CHUNK_BEG+1)) "$FNAME" | head -c 5)" != "HMMER" ]]; then
                echo "Error: '$FNAME' does not have \"HMMER\" at byte $CHUNK_BEG; pressed/binary HMM" \
                     "files cannot be split. Pass the plain-ASCII .hmm file instead." >&2
                return 1
        fi

        # tail -c +OFF expects a 1-based offset; grep's offsets are relative to
        # the chunk start and are made absolute below
        local -a MODEL_OFF
        mapfile -t MODEL_OFF < <(tail -c +$((CHUNK_BEG+1)) "$FNAME" | head -c $((CHUNK_END-CHUNK_BEG)) | grep -bo "^HMMER" | cut -d: -f1)

        local N_MODELS="${#MODEL_OFF[@]}"

        if [[ "$N_MODELS" -lt "$N_SPLIT" ]]; then
                echo "Error: '$FNAME' holds $N_MODELS model(s) in bytes [$CHUNK_BEG,$CHUNK_END), fewer than the $N_SPLIT part(s) requested" >&2
                return 1
        fi

        local j
        for((j=0;j<N_MODELS;j++)); do
                MODEL_OFF[j]=$((MODEL_OFF[j] + CHUNK_BEG))
        done

        MODEL_OFF[N_MODELS]=$CHUNK_END

        local N_MODELS_DIV=$((N_MODELS / N_SPLIT))
        local N_MODELS_MOD=$((N_MODELS % N_SPLIT))

        # compact MODEL_OFF[N_MODELS+1] into START_OFF[N_SPLIT+1]; the first
        # N_MODELS_MOD parts take one model more than the remaining ones
        local -a START_OFF
        local START_IDX

        START_OFF[0]="${MODEL_OFF[0]}"

        for((i=1;i<N_SPLIT;i++)); do

                START_IDX=$(( i*N_MODELS_DIV + (i < N_MODELS_MOD ? i : N_MODELS_MOD) ))
                START_OFF[i]=${MODEL_OFF[START_IDX]}
        done
        START_OFF[N_SPLIT]=$CHUNK_END

        local FNAME_PFIX="$(basename "${FNAME}")"
        FNAME_PFIX="${FNAME_PFIX%.hmm}"

        local -a COPY_PIDS

        local SIZE
        local PART_FILE

        for((i=0;i<N_SPLIT;i++)); do

                #printf "begin offsets for part %2d: %10d\n" $i ${START_OFF[$i]}

                SIZE=$((START_OFF[i+1] - START_OFF[i]))

                PART_FILE="$PART_DIR/${FNAME_PFIX}_$i.hmm"

                (dd if="$FNAME" of="$PART_FILE"     \
                 bs=4M iflag=skip_bytes,count_bytes \
                 skip="${START_OFF[$i]}"            \
                 count="$SIZE"                      \
                 status=none) &

                COPY_PIDS+=("$!")

                HMM_PARTS+=("$PART_FILE")
        done
        
        #wait "${COPY_PIDS[@]}"

        # wait on the whole array reports only the LAST pid's status, so check
        # each copy: a part truncated by a full filesystem would otherwise go
        # unnoticed and silently produce incomplete results
        local RC=0
        local PID
        for PID in "${COPY_PIDS[@]}"; do
                wait "$PID" || RC=1
        done

        if [[ $RC -ne 0 ]]; then
                echo "Error: dd failed while splitting '$FNAME' into '$PART_DIR'" >&2
                return 1
        fi

        return 0
}

function node_ncore {
        cat /sys/devices/system/node/node${1}/cpu*/topology/core_id | sort -u | wc -l
}

function node_nthr_xcore {
        cat /sys/devices/system/node/node${1}/cpu*/topology/core_id | sort | uniq -c | head -n 1 | awk '{print $1}'
}

# input checks

if [[ -z "$HMM_FILE" || -z "$SEQ_FILE" ]]; then
        echo "Error: missing input arguments."
        echo "Usage: $0 <HMM_FILE> <SEQ_FILE> [<CHUNK_OFF> <CHUNK_SIZE>]"
        exit 1
fi

if [[ ! -f "$HMM_FILE" || ! -r "$HMM_FILE" ]]; then
        echo "Error: HMM file '$HMM_FILE' is missing or not readable."
        exit 1
fi

if [[ -n "$CHUNK_OFF" || -n "$CHUNK_SIZE" ]]; then
        if [[ ! "$CHUNK_OFF" =~ ^[0-9]+$ || ! "$CHUNK_SIZE" =~ ^[0-9]+$ ]] || \
           (( CHUNK_SIZE == 0 || CHUNK_OFF + CHUNK_SIZE > $(file_size "$HMM_FILE") )); then
                echo "Error: invalid chunk (offset '$CHUNK_OFF', size '$CHUNK_SIZE') for '$HMM_FILE'."
                exit 1
        fi
fi

if [[ ! -f "$SEQ_FILE" || ! -r "$SEQ_FILE" ]]; then
        echo "Error: sequence file '$SEQ_FILE' is missing or not readable."
        exit 1
fi

if [[ ! -d "$TEMP_DIR" || ! -x "$TEMP_DIR" || ! -w "$TEMP_DIR" ]]; then
        echo "Error: temporary directory '$TEMP_DIR' is missing or lacks write permissions."
        exit 1
fi

DO_VALIDATION=0
if [[ -f "$VALIDATION_SCRIPT" && -x "$VALIDATION_SCRIPT" ]] && \
   [[ -f "$REFERENCE_OUTPUT" && -r "$REFERENCE_OUTPUT" ]] && \
   [[ -z "$CHUNK_OFF" ]]; then
    DO_VALIDATION=1
fi

if echo device_query | nvidia-cuda-mps-control &> /dev/null; then
        echo "MPS server detected, enabling MLP_PART run..."
        USE_MLO_PART="1"
        N_STREAM=$((N_STREAM / 2))
fi

HOME_DIR=$(pwd)

if [[ $USE_MLO_PART == 0 ]]; then
        N_GPU=$(nvidia-smi -L | wc -l)
else
        N_GPU=$(echo device_query | nvidia-cuda-mps-control | grep "MLOPart" | wc -l)
fi

SEQBUF_OPT=${SEQBUF_LEN:+"--seq_buffer $SEQBUF_LEN"}
HMMBUF_OPT=${HMMBUF_LEN:+"--hmm_buffer $HMMBUF_LEN"}

# find gpus connected to each numa node
declare -A NODE_TO_GPUS # -A (Associative Array) so "-1" is a valid key

if [[ $USE_MLO_PART == 0 ]]; then
        while IFS=', ' read -r IDX BUSID; do 

                BUSID=${BUSID#0000}  # remove the fisrt 4 0s
                BUSID="${BUSID,,}"   # to lowercase

                NUMA_NODE=$(cat "/sys/bus/pci/devices/$BUSID/numa_node")
                (( NUMA_NODE < 0 )) && NUMA_NODE=0 # sysfs reports -1 when unknown

                NODE_TO_GPUS[$NUMA_NODE]+=",$IDX"

        done < <(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader)
else
        while IFS=', ' read -r IDX BUSID; do 

                BUSID="${BUSID%0}"   # remove last 0
                BUSID="${BUSID/./:}" # replace '.' with ':' 
                BUSID="${BUSID,,}"   # to lowercase

                NUMA_NODE=$(cat "/sys/bus/pci/devices/$BUSID/numa_node");
                (( NUMA_NODE < 0 )) && NUMA_NODE=0 # sysfs reports -1 when unknown

                NODE_TO_GPUS[$NUMA_NODE]+=",$IDX"
        done < <(echo device_query | nvidia-cuda-mps-control | grep "MLOPart" | tr -s ' ' | cut -d' ' -f -2)
fi

# remove first comma of each gpu set
for NODE in "${!NODE_TO_GPUS[@]}"; do
        NODE_TO_GPUS[$NODE]="${NODE_TO_GPUS[$NODE]/,/}"
done

NODES=($(printf '%s\n' "${!NODE_TO_GPUS[@]}" | sort -n))
N_NODES=${#NODES[@]}

if [[ $N_NODES -lt 1 ]]; then
        echo "Error: no usable GPU found (nvidia-smi listed none, or the MPS device_query" \
             "returned no MLOPart entries)."
        exit 1
fi

# per-run part directory, so concurrent runs never collide on part file names
PART_DIR=$(mktemp -d -p "$TEMP_DIR" hmmparts.XXXXXXXX) || exit 1

T_BEG=$EPOCHREALTIME

echo "Splitting input hmm file ($(file_hsize "$HMM_FILE")) in $N_NODES part(s)..."

if ! split_hmm_file "$HMM_FILE" "$N_NODES"; then
        rm -rf "$PART_DIR"
        exit 1
fi

for((i=0;i<N_NODES;i++)); do
        echo -e "\t${HMM_PARTS[$i]} ($(file_hsize "${HMM_PARTS[$i]}"))"
done

T_END=$EPOCHREALTIME
WALLTIME=$(echo "$T_END - $T_BEG" | bc)

echo -e "...done in $(printf "%.2f" $WALLTIME) secs\n"

echo -e "Found $N_NODES numa node(s):"

declare -A GPU_X_NODE

for((i=0;i<N_NODES;i++)); do

        NODE="${NODES[$i]}"
        GPU_LIST="${NODE_TO_GPUS[$NODE]}"
        NCORE=$(node_ncore "$NODE")
        NTH_X_CORE=$(node_nthr_xcore "$NODE")

	GPU_X_NODE[$NODE]=$(echo "$GPU_LIST" | awk -F, '{print NF}')

        echo -e "\tnode $NODE: $NCORE cores, $NTH_X_CORE threads/core, ${GPU_X_NODE[$NODE]} GPUs"
done

echo -e "\nLaunching $N_NODES cu_hpc_hmmsearch process(es) with OMP_PLACES=\"$OMP_PLACES\", OMP_PROC_BIND=\"$OMP_PROC_BIND\"..."

T_BEG=$EPOCHREALTIME

for((i=0; i<N_NODES; i++)); do

        NODE="${NODES[$i]}"
        GPU_LIST="${NODE_TO_GPUS[$NODE]}"

        NCORE=$(node_ncore "$NODE")
        NTH_X_CORE=$(node_nthr_xcore "$NODE")

        NTHR=$((NCORE*NTH_X_CORE))

	N_OVERSUBSC=$((GPU_X_NODE[$NODE] * N_STREAM))

        echo -ne "\tproc $i: numa node $NODE, $NTHR+$N_OVERSUBSC threads," \
                 "gpus '${GPU_LIST}',"\
                 "$N_STREAM streams/gpu, pid "

        OUTFILE="$OUTFILE_PREFIX${i}.out"

	( time                                         \
          numactl --cpunodebind $NODE --membind $NODE  \
	  "$HOME_DIR"/cu_hpc_hmmsearch                 \
                          --cpu $((NTHR+N_OVERSUBSC))  \
                          --gpu-list $GPU_LIST         \
                          --nstream $N_STREAM          \
                          --sortseq                    \
	                  $SEQBUF_OPT                  \
		          $HMMBUF_OPT                  \
	                  -o "$OUTFILE"                \
		          --noali                      \
			  "${HMM_PARTS[$i]}"           \
			  "$SEQ_FILE"                  \
	) &> $STDOUTF_PREFIX${i}.out &

        CURR_PID=$!
        echo $CURR_PID

	PIDS+=("$CURR_PID")
done
echo -ne "...done\n\nWaiting for pid(s): ${PIDS[*]}..."
wait "${PIDS[@]}"

T_END=$EPOCHREALTIME
WALLTIME=$(echo "$T_END - $T_BEG" | bc)

echo -e "done in $(printf "%.2f" $WALLTIME) secs\n"

echo -e "Output files:"
for((i=0;i<N_NODES;i++)); do
        OUTFILE="$OUTFILE_PREFIX${i}.out"
        echo -e "\t$OUTFILE ($(file_hsize "$OUTFILE"))"
done
echo

if [[ "${HMM_PARTS[0]}" != "$HMM_FILE" ]]; then
        echo -e "Removing temporary files:"
        for((i=0;i<N_NODES;i++)); do
                echo -e "\t${HMM_PARTS[$i]}"
        done
        echo
fi
rm -rf "$PART_DIR"

#Validate the final result
if [[ $DO_VALIDATION == 1 ]]; then
        echo "Validating results..."
        for((i=0;i<N_NODES;i++)); do
                cat "$OUTFILE_PREFIX${i}.out"
        done | exec "$VALIDATION_SCRIPT" "$REFERENCE_OUTPUT" /dev/stdin
fi
