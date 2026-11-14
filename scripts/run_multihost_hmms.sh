#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause


# Hosts to run on, one HMM chunk each. Every host must reach the others with
# key-based ssh, and must see the same directory tree as the invoking host:
# this directory (with cu_hpc_hmmsearch in it), the HMM file and the sequence
# file, all at the same paths.
HOSTS=(spark1 spark2 spark3 spark4)

# per-node launcher, run on every host with its (offset, size) chunk
RUN_SCRIPT="$(cd "$(dirname "$0")" && pwd)/run_parallel_hmms.sh"

# host i's standard output goes to ${LOG_PREFIX}<i>_<host>.out in this directory
LOG_PREFIX="multihost_"

#
# no need to modify variables below this line
#

HMM_FILE="$1"
SEQ_FILE="$2"

declare -a PIDS

# On Ctrl+C, send SIGTERM to run_parallel_hmms.sh on every host, so that its
# own cleanup() runs there, and wait for those cleanups to finish. Killing the
# local ssh clients would not do it: without a terminal, the remote side gets
# no signal when the connection drops.
# SIGTERM rather than SIGINT because bash ignores SIGINT in background jobs
# (here, the local run) and a trap cannot re-enable it.
# Each run prints its pid as the first line of its log, read back here.
function cleanup {
        trap - SIGINT SIGTERM # a second Ctrl+C exits at once, without waiting

        echo -e "\nInterrupted, stopping the runs on all hosts (Ctrl+C again to stop waiting)..." >&2

        local i
        local RPID
        for((i=0;i<${#PIDS[@]};i++)); do

                RPID=$(sed -n '1s/^pid: \([0-9]\+\)$/\1/p' "${LOG_PREFIX}${i}_${HOSTS[$i]}.out" 2>/dev/null)

                if [[ -z "$RPID" ]]; then
                        # not started yet: drop the connection; a run that
                        # starts after this will not be stopped
                        echo -e "\tWarning: no pid yet for host ${HOSTS[$i]}, it may still start" >&2
                        kill "${PIDS[$i]}" 2>/dev/null
                elif is_local_host "${HOSTS[$i]}"; then
                        kill -TERM "$RPID" 2>/dev/null
                else
                        # sshd starts the command in a new session, so the run
                        # leads its own process group (pgid == pid): signal the
                        # whole group, cu_hpc_hmmsearch included, as a Ctrl+C
                        # typed in a terminal would
                        ssh -n -o BatchMode=yes "${HOSTS[$i]}" "kill -TERM -- -$RPID" 2>/dev/null &
                fi
        done

        # waits for the kill commands and for the runs, which end once their
        # cleanup() is done
        wait
        exit 1
}

trap cleanup SIGINT SIGTERM

function is_local_host {
        [[ "$1" == "localhost" || "$1" == "$(hostname)" || "$1" == "$(hostname -s)" ]]
}

# split_hmm_chunks <hmm file> <n chunks>
#
# Computes <n chunks> byte ranges of <hmm file> holding as close to an equal
# NUMBER OF MODELS as possible, as split_hmm_file() in run_parallel_hmms.sh
# does, so that no chunk is empty. Results go to the globals:
#   START_OFF[0..n]  chunk i is [START_OFF[i], START_OFF[i+1]) (bytes)
#   CHUNK_NMOD[0..n-1] number of models in chunk i
#   N_MODELS         number of models in the file
#
# Returns 0 on success and 1 on any failure; the caller MUST check the status.
function split_hmm_chunks {

        local FNAME="$1"
        local N_SPLIT="$2"

        START_OFF=()
        CHUNK_NMOD=()

        if [[ "$N_SPLIT" -lt 1 ]]; then
                echo "Error: invalid number of chunks requested ($N_SPLIT)" >&2
                return 1
        fi

        # same check as split_hmm_file() in run_parallel_hmms.sh
        if [[ "$(head -c 5 "$FNAME")" != "HMMER" ]]; then
                echo "Error: '$FNAME' does not start with \"HMMER\"; pressed/binary HMM" \
                     "files cannot be split. Pass the plain-ASCII .hmm file instead." >&2
                return 1
        fi

        local -a MODEL_OFF
        mapfile -t MODEL_OFF < <(grep -bo "^HMMER" "$FNAME" | cut -d: -f1)

        N_MODELS=${#MODEL_OFF[@]}

        if [[ $N_MODELS -lt $N_SPLIT ]]; then
                echo "Error: '$FNAME' holds $N_MODELS model(s), fewer than the $N_SPLIT chunk(s) requested" >&2
                return 1
        fi

        local N_MODELS_DIV=$((N_MODELS / N_SPLIT))
        local N_MODELS_MOD=$((N_MODELS % N_SPLIT))

        # the first N_MODELS_MOD chunks take one model more than the others
        local START_IDX
        local i
        for((i=0;i<N_SPLIT;i++)); do
                START_IDX=$(( i*N_MODELS_DIV + (i < N_MODELS_MOD ? i : N_MODELS_MOD) ))
                START_OFF[i]=${MODEL_OFF[START_IDX]}
                CHUNK_NMOD[i]=$((N_MODELS_DIV + (i < N_MODELS_MOD ? 1 : 0) ))
        done
        START_OFF[N_SPLIT]=$(stat -c "%s" "$FNAME")

        return 0
}

if [[ -z "$HMM_FILE" || -z "$SEQ_FILE" ]]; then
        echo "Error: missing input arguments."
        echo "Usage: $0 <HMM_FILE> <SEQ_FILE>"
        exit 1
fi

if [[ ! -f "$HMM_FILE" || ! -r "$HMM_FILE" ]]; then
        echo "Error: HMM file '$HMM_FILE' is missing or not readable."
        exit 1
fi

N_HOSTS=${#HOSTS[@]}

declare -a START_OFF
declare -a CHUNK_NMOD
N_MODELS=0

if ! split_hmm_chunks "$HMM_FILE" "$N_HOSTS"; then
        exit 1
fi

echo "Launching on $N_HOSTS host(s) ($N_MODELS models):"

T_BEG=$EPOCHREALTIME

for((i=0;i<N_HOSTS;i++)); do

        HOST="${HOSTS[$i]}"
        OFF=${START_OFF[i]}
        SIZE=$((START_OFF[i+1] - START_OFF[i]))

        # command line run on the host, quoted so paths with spaces survive ssh;
        # exec keeps the shell's pid, printed first, for cleanup() to signal
        CMD="cd $(printf %q "$PWD") && echo \"pid: \$\$\" && exec $(printf '%q ' "$RUN_SCRIPT" "$HMM_FILE" "$SEQ_FILE" "$OFF" "$SIZE")"
        #CMD="cd $(printf %q "$PWD") && hostname"

        if is_local_host "$HOST"; then
                bash -c "$CMD" &> "${LOG_PREFIX}${i}_${HOST}.out" &
        else
                ssh -n -o BatchMode=yes "$HOST" "$CMD" &> "${LOG_PREFIX}${i}_${HOST}.out" &
        fi
        PIDS+=("$!")

        printf "%16s - offset: %11d, size: %11d, models: %6d, log file: %s\n" "$HOST" "$OFF" "$SIZE" "${CHUNK_NMOD[i]}" "${LOG_PREFIX}${i}_${HOST}.out"
done

echo -n "Waiting for all hosts..."

#wait "${PIDS[@]}"

# wait on each pid separately: waiting on the whole array reports only the
# last one's status
RC=0
for((i=0;i<N_HOSTS;i++)); do
        if ! wait "${PIDS[$i]}"; then
                echo -e "\n\tError: host ${HOSTS[$i]} failed, see ${LOG_PREFIX}${i}_${HOSTS[$i]}.out" >&2
                RC=1
        fi
done

T_END=$EPOCHREALTIME
WALLTIME=$(echo "$T_END - $T_BEG" | bc)

echo "done in $(printf "%.2f" $WALLTIME) secs"

exit $RC
