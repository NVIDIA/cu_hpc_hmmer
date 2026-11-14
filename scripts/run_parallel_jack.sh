#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


# Split SEQUENCE QUERY files will be created here.
# These files can be quite large, so it is
# advisable to use a high performance filesystem
# for this directory.
TEMP_DIR="${TMPDIR:-/tmp}"

# cu_hpc_jackhmmer output files' location and prefix,
# defualts to invocation dir.
OUTDATA_DIR="."
OUTFILE_PREFIX="${OUTDATA_DIR}/data_proc_$(hostname -s)_"

# Prefix for the file names used to redirect
# the standard output of each cu_hpc_jackhmmer instance.
# These files will be created in the directory
# from which this script is invoked.
STDOUTF_PREFIX="out_proc_$(hostname -s)_"

# Size of cu_hpc_jackhmmer sequences buffer
SEQBUF_LEN=600000

# Size of cu_hpc_jackhmmer models buffer
QRYBUF_LEN=128

# number of CUDA streams per GPU
N_STREAM=8

export OMP_PLACES=sockets
export OMP_PROC_BIND=spread

#
# no need to modify variables below this line
#

QRY_FILE="$1"
SEQ_FILE="$2"

USE_MLO_PART="0"

# per-run subdirectory of TEMP_DIR holding the split parts, so that concurrent
# runs on the same query file don't write the same part file names
PART_DIR=""

declare -a QRY_PARTS
declare -a PIDS

function cleanup {
        if [[ ${#PIDS[@]} -gt 0 ]]; then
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

# split_qry_file <query fasta> <n parts>
#
# Splits <query fasta> into <n parts> parts, round-robin over the records after
# sorting them longest-first, and returns their paths in the global QRY_PARTS
# array.
#
# Returns 0 on success and 1 on any failure; the caller MUST check the status.
# (Returning rather than exiting matters: were this called from a command
# substitution, an exit here would only terminate the subshell.)
function split_qry_file {

        local FNAME="$1"
        local N_SPLIT="$2"

        local EXT=".fasta"

        QRY_PARTS=()

        if [[ "$N_SPLIT" -lt 1 ]]; then
                echo "Error: invalid number of parts requested ($N_SPLIT)" >&2
                return 1
        fi

        if [[ "$N_SPLIT" -eq 1 ]]; then
                QRY_PARTS=("$FNAME")
                return 0
        fi

        # No records at all means the input isn't plain FASTA -- a different
        # format, or a binary one, on which grep reports no matches whatsoever.
        # Fewer records than parts would leave some parts empty, and jackhmmer
        # would then be launched on an empty query file.
        local N_QRY
        N_QRY=$(grep -c "^>" "$FNAME")

        if [[ "$N_QRY" -eq 0 ]]; then
                echo "Error: '$FNAME' holds no FASTA records ('>' at line start);" \
                     "pass a plain FASTA query file." >&2
                return 1
        fi

        if [[ "$N_QRY" -lt "$N_SPLIT" ]]; then
                echo "Error: '$FNAME' holds $N_QRY quer(y|ies), fewer than the $N_SPLIT part(s) requested" >&2
                return 1
        fi

        local FNAME_PFIX="$(basename "${FNAME}")"
        FNAME_PFIX="$PART_DIR/${FNAME_PFIX%$EXT}_"

        # split -d numbers the parts with a fixed-width suffix, so it needs
        # enough digits for the highest index: with -a 1 and more than 10 parts
        # it fails with "output file suffixes exhausted"
        local LAST_IDX=$((N_SPLIT-1))
        local SUF_LEN=${#LAST_IDX}

        local -a PIPE_RC

        cat "$FNAME" | \
        sed -z -e 's/\n\([^>]\)/__NEW_LINE__\1/g' | \
        awk '{printf "%d %s\n", length($0), $0}' | \
        sort -r -n -k 1 | \
        split -d -n r/$N_SPLIT -a "$SUF_LEN" --additional-suffix "$EXT" - "$FNAME_PFIX"

        # a pipeline's status is that of its LAST command only, so check every
        # stage: a sort spilling into a full TMPDIR would otherwise leave
        # silently truncated parts behind
        PIPE_RC=("${PIPESTATUS[@]}")

        local RC
        for RC in "${PIPE_RC[@]}"; do
                if [[ "$RC" -ne 0 ]]; then
                        echo "Error: failed to split '$FNAME' (pipeline status: ${PIPE_RC[*]})" >&2
                        return 1
                fi
        done

        local CURR_FILE

        for((i=0;i<N_SPLIT;i++)); do
                CURR_FILE="${FNAME_PFIX}$(printf "%0${SUF_LEN}d" "$i")${EXT}"
                if ! sed -i -e 's/[0-9]\+ //; s/__NEW_LINE__/\n/g' "$CURR_FILE"; then
                        echo "Error: failed to post-process part '$CURR_FILE'" >&2
                        return 1
                fi
                QRY_PARTS+=("$CURR_FILE")
        done

        return 0
}

function node_ncore {
        cat /sys/devices/system/node/node${1}/cpu*/topology/core_id | sort -u | wc -l
}

function node_nthr_xcore {
        cat /sys/devices/system/node/node${1}/cpu*/topology/core_id | sort | uniq -c | head -n 1 | awk '{print $1}'
}

# input checks

if [[ -z "$QRY_FILE" || -z "$SEQ_FILE" ]]; then
        echo "Error: missing input arguments."
        echo "Usage: $0 <QRY_FILE> <SEQ_FILE>"
        exit 1
fi

if [[ ! -f "$QRY_FILE" || ! -r "$QRY_FILE" ]]; then
        echo "Error: QRY file '$QRY_FILE' is missing or not readable."
        exit 1
fi

if [[ ! -f "$SEQ_FILE" || ! -r "$SEQ_FILE" ]]; then
        echo "Error: sequence file '$SEQ_FILE' is missing or not readable."
        exit 1
fi

if [[ ! -d "$TEMP_DIR" || ! -x "$TEMP_DIR" || ! -w "$TEMP_DIR" ]]; then
        echo "Error: temporary directory '$TEMP_DIR' is missing or lacks write permissions."
        exit 1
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
QRYBUF_OPT=${QRYBUF_LEN:+"--qry_buffer $QRYBUF_LEN"}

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
PART_DIR=$(mktemp -d -p "$TEMP_DIR" jackparts.XXXXXXXX) || exit 1

T_BEG=$EPOCHREALTIME

echo "Splitting input query file ($(file_hsize "$QRY_FILE")) in $N_NODES part(s)..."

if ! split_qry_file "$QRY_FILE" "$N_NODES"; then
        rm -rf "$PART_DIR"
        exit 1
fi

for((i=0;i<N_NODES;i++)); do
        echo -e "\t${QRY_PARTS[$i]} ($(file_hsize "${QRY_PARTS[$i]}"))"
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

echo -e "\nLaunching $N_NODES cu_hpc_jackhmmer process(es) with OMP_PLACES=\"$OMP_PLACES\", OMP_PROC_BIND=\"$OMP_PROC_BIND\"..."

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
	  "$HOME_DIR"/cu_hpc_jackhmmer                 \
                          --cpu $((NTHR+N_OVERSUBSC))  \
                          --gpu-list $GPU_LIST         \
                          --nstream $N_STREAM          \
                          --sortseq                    \
	                  $SEQBUF_OPT                  \
		          $QRYBUF_OPT                  \
	                  -o "$OUTFILE"                \
		          --noali                      \
			  "${QRY_PARTS[$i]}"           \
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

rm -rf "$PART_DIR"
