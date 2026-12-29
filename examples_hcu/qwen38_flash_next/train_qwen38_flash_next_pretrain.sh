#!/bin/bash

set -euo pipefail
CURRENT_DIR=$( cd $( dirname $0 ) && pwd )
MEGATRON_PATH=$( dirname $( dirname ${CURRENT_DIR}))
BRIDGE_ENV_SCRIPT="${BRIDGE_ENV_SCRIPT:-${MEGATRON_PATH}/examples_hcu/env.sh}" # cluster env script (NCCL/IB vars, PYTHONPATH, HCU recipe registration); override with --env BRIDGE_ENV_SCRIPT=<path>

# default env
PORT=${PORT:-12345} # Set the SSH port by running /usr/sbin/sshd -p <port> inside the Docker container on each node. For example: /usr/sbin/sshd -p 12345
DATA_PATH=${DATA_PATH:-/path/to/wikitext2_qwen38_train_text_document}
export LOCAL_HF_PATH=${LOCAL_HF_PATH:-/path/to/Qwen3.8-Flash-Next}
LOCAL_CORE_PATH=${LOCAL_CORE_PATH:-/path/to/Qwen3.8-Flash-Next-core-text}

# ===================================== Launch Mode =====================================
RECIPE=${1:-}
MODE=${2:-}
HOSTFILE=${3:-}
NODES=${4:-}
PROFILING="" # If you want to profiling, please set this var to torch

RED="\033[31m"
GREEN="\033[32m"
YELLOW="\033[33m"
RESET="\033[0m"

# supported recipes
SUPPORTED_RECIPES=(
    qwen38_flash_next_text_frozen_ngram_pretrain_256gpu_bw1000_bf16_muon_config
    qwen38_flash_next_text_frozen_ngram_pretrain_32gpu_bw1000_bf16_muon_test_config
    qwen38_flash_next_text_frozen_ngram_pretrain_16gpu_bw1300_bf16_muon_test_config
)

# Validate RECIPE argument
if [[ -z ${RECIPE} ]]; then
    echo -e "${RED}ERROR: missing recipe argument.${RESET}"
    echo -e "${YELLOW}Supported recipes:${RESET}"
    printf "  - %s\n" "${SUPPORTED_RECIPES[@]}"
    echo ""
    echo "Usage: $0 <RECIPE> <MODE> [HOSTFILE] [NODES]"
    echo "  MODE: dryrun | pretrain"
    exit 1
fi

# ===================================== Multi-node Topology =====================================
if [[ ${RECIPE} == *bw1300* ]]; then
    GPUS=${GPUS:-4}
else
    GPUS=${GPUS:-8}
fi
MASTER_ADDR=127.0.0.1
MASTER_PORT=29501

# NNODES comes from the hostfile line count, or $3, or 1.
if [[ -n ${HOSTFILE} ]]; then
    [[ -f ${HOSTFILE} ]] || { echo "ERROR: ${HOSTFILE} not found."; exit 1; }
    HOSTFILE=$(cd $(dirname ${HOSTFILE}) && pwd)/$(basename ${HOSTFILE})
    AVAILABLE_NODES=$(grep -cve '^[[:space:]]*$' ${HOSTFILE})
    NNODES=${NODES:-${AVAILABLE_NODES}}
    if (( NNODES > AVAILABLE_NODES )); then
        echo "ERROR: node count ${NNODES} exceeds ${AVAILABLE_NODES} host(s) in ${HOSTFILE}."
        exit 1
    fi
    # First host is the rendezvous master; mpirun places local rank 0 there.
    MASTER_ADDR=$(grep -ve '^[[:space:]]*$' ${HOSTFILE} | sed -n 1p | awk '{print $1}')
else
    NNODES=${NODES:-1}
    if (( NNODES > 1 )); then
        echo "ERROR: multi-node run requires a hostfile."
        exit 1
    fi
fi

# One mpirun process per node (slots=1); each starts its own torchrun
# for that node's GPUs. The remote command is assembled as a string
# because --node_rank must stay literal until it is evaluated on the
# remote host, where mpirun sets OMPI_COMM_WORLD_RANK.
HOSTFILE_SLOTS=${CURRENT_DIR}/hostfile_slots
grep -ve '^[[:space:]]*$' ${HOSTFILE} | sed -n "1,${NNODES}p" | awk '{print $1" slots=1"}' > ${HOSTFILE_SLOTS}
WORLD_GPUS=$((NNODES * GPUS))

# ===================================== Data Config =====================================
DATA_CONFIG=(
    dataset.data_path=${DATA_PATH}
)

# ===================================== Train Config =====================================
TRAIN_ITERS=${TRAIN_ITERS:-100}

TRAIN_CONFIG=(
    train.train_iters=${TRAIN_ITERS}
    validation.eval_interval=0
    validation.eval_iters=0
    rng.seed=5678
    scheduler.lr_warmup_iters=$(( TRAIN_ITERS / 10 ))
    scheduler.lr_decay_iters=${TRAIN_ITERS}
    tokenizer.tokenizer_model=${LOCAL_HF_PATH}
    dist.distributed_timeout_minutes=120
)

# ===================================== Optimizer Config =====================================
OPTIMIZER_CONFIG=(
)

# ===================================== Parallel Config =====================================
# Values are ordered as: TP PP EP ETP CP MOE_FLEX_DISPATCHER_BACKEND MOE_FLEX_DISPATCHER_NUM_SMS.
# Add every new recipe here so its topology is explicit.
declare -A RECIPE_CONFIG=(
    # BW1000 recipes
    [qwen38_flash_next_text_frozen_ngram_pretrain_256gpu_bw1000_bf16_muon_config]="4 1 32 1 1 deepep 42"
    [qwen38_flash_next_text_frozen_ngram_pretrain_32gpu_bw1000_bf16_muon_test_config]="2 1 16 1 1 deepep 42"

    # BW1300 recipes
    [qwen38_flash_next_text_frozen_ngram_pretrain_16gpu_bw1300_bf16_muon_test_config]="2 1 16 1 1 deepep 24"
)

VALUES=${RECIPE_CONFIG[${RECIPE}]:-}
if [[ -z ${VALUES} ]]; then
    echo -e "${RED}ERROR: no parallel configuration for ${RECIPE}.${RESET}"
    echo "Add it to RECIPE_CONFIG before launching this recipe."
    exit 1
fi

read -r TP PP EP ETP CP MOE_FLEX_DISPATCHER_BACKEND MOE_FLEX_DISPATCHER_NUM_SMS <<< "${VALUES}"

PARALLEL_CONFIG=(
    model.tensor_model_parallel_size=${TP}
    model.pipeline_model_parallel_size=${PP}
    model.expert_model_parallel_size=${EP}
    model.expert_tensor_parallel_size=${ETP}
    model.context_parallel_size=${CP}
)

# ===================================== Model Config =====================================
MODEL_CONFIG=(
)

# ===================================== Checkpoint & Logging Config =====================================
SAVE_DIR=${CURRENT_DIR}/${RECIPE}_tp${TP}_pp${PP}_ep${EP}_etp${ETP}_cp${CP}
CONFIG_DUMP=${SAVE_DIR}/${RECIPE}.yaml

CKPT_AND_LOGGING_CONFIG=(
    checkpoint.pretrained_checkpoint=${LOCAL_CORE_PATH}/iter_0000000
    checkpoint.load=${SAVE_DIR}/ckpt
    checkpoint.save=${SAVE_DIR}/ckpt
    checkpoint.save_interval=100
    logger.tensorboard_dir=${SAVE_DIR}/tb_logs
    logger.save_config_filepath=${CONFIG_DUMP}
)

# ===================================== Profiler Config =====================================
PROFILE_RANKS="[$(seq -s, 0 $(( WORLD_GPUS / PP )) $(( WORLD_GPUS - 1 )))]"

PROFILING_CONFIG=(
    profiling.use_pytorch_profiler=true
    profiling.profile_ranks=${PROFILE_RANKS}
    profiling.profile_step_start=8
    profiling.profile_step_end=9
    profiling.pytorch_profiler_collect_callstack=true
)

# ===================================== Summary =====================================
mkdir -p ${SAVE_DIR}/${MODE}_logs
echo "======================================"
echo -e "${YELLOW}Qwen3.8-Flash-Next ${MODE}${RESET}"
echo "======================================"
echo "Mode:        ${MODE}"
echo "Recipe:      ${RECIPE}"
echo "Nodes:       ${NNODES}"
echo "GPUs:        ${GPUS}/node, ${WORLD_GPUS} total   (TP=${TP}, PP=${PP}, EP=${EP}, ETP=${ETP}, CP=${CP})"
echo "Iters:       ${TRAIN_ITERS}"
echo "Save dir:    ${SAVE_DIR}"
echo "Master:      ${MASTER_ADDR}:${MASTER_PORT}"
echo "======================================"

# ===================================== Execution =====================================
# Apply the HCU patch, then run. patch_apply is idempotent; if the tree is in a
# mixed state (e.g. a previously half-applied patch), revert everything and retry.
cd ${MEGATRON_PATH}
./examples_hcu/commom_patch/patch_apply.sh examples_hcu/commom_patch/*.patch examples_hcu/qwen38_flash_next/qwen38_flash_next.patch
cd ${CURRENT_DIR}

env_args=(
    -x COLUMNS=198
    -x PATH
    -x LD_LIBRARY_PATH
    -x LOCAL_HF_PATH
    -x MASTER_ADDR=${MASTER_ADDR}
    -x MASTER_PORT=${MASTER_PORT}
)
SAVE_LOG=${SAVE_DIR}/${MODE}_logs/mpi_$(date +%F-%H%M).log

# ------------------------------------------------------------------------------
# Phase 1: HF -> Megatron import (skipped if the base checkpoint already exists)
# ------------------------------------------------------------------------------

if [[ ${RECIPE} == *bw1000* ]]; then
    conver_nodes=4
    conver_tp=8
    conver_pp=1
    conver_ep=32
    conver_etp=1
else
    conver_nodes=2
    conver_tp=4
    conver_pp=1
    conver_ep=8
    conver_etp=1
fi

CONVER_ARGS=(
    --executor manual
    --device gpu
    --nodes ${conver_nodes}
    --gpus-per-node ${GPUS}
    --node-rank '${OMPI_COMM_WORLD_RANK}'
    --master-addr ${MASTER_ADDR}
    --master-port ${MASTER_PORT}
    --hf-model ${LOCAL_HF_PATH}
    --megatron-path ${LOCAL_CORE_PATH}
    --torch-dtype bfloat16
    --moe-flex-dispatcher-backend ${MOE_FLEX_DISPATCHER_BACKEND}
    --moe-flex-dispatcher-num-sms ${MOE_FLEX_DISPATCHER_NUM_SMS}
    --tp ${conver_tp}
    --pp ${conver_pp}
    --ep ${conver_ep}
    --etp ${conver_etp}
    --distributed-timeout-minutes 120
    --low-memory-save
    --text-only
)

if [ -e "${LOCAL_CORE_PATH}/iter_0000000/.metadata" ]; then
    echo -e "${GREEN}Phase 1: base checkpoint already present at ${LOCAL_CORE_PATH} - skipping import.${RESET}"
else
    echo -e "${GREEN}Phase 1: importing ${LOCAL_HF_PATH} -> ${LOCAL_CORE_PATH} (TP=${conver_tp} PP=${conver_pp} EP=${conver_ep} ETP=${conver_etp})${RESET}"
    mpirun -np ${conver_nodes} \
           --hostfile ${HOSTFILE_SLOTS} \
           --allow-run-as-root \
           --bind-to none \
           --output :raw \
           --mca plm_rsh_args "-p ${PORT}" \
           "${env_args[@]}" \
           bash -c "
           source ${BRIDGE_ENV_SCRIPT} && \
           cd ${MEGATRON_PATH}/scripts/conversion && \
           bash convert.sh import \
           ${CONVER_ARGS[*]}" 2>&1 | tee "${SAVE_LOG}"
fi

# ------------------------------------------------------------------------------
# Phase 2: Pretrain
# ------------------------------------------------------------------------------

echo -e "${GREEN}Phase 2: Pretrain with recipe ${RECIPE}${RESET}"
case "${MODE}" in
    dryrun)
        source ${BRIDGE_ENV_SCRIPT}
        python ${MEGATRON_PATH}/scripts/training/run_recipe.py \
            --recipe ${RECIPE} \
            --mode ${MODE} \
            --dry-run \
            "${DATA_CONFIG[@]}" \
            "${TRAIN_CONFIG[@]}" \
            "${OPTIMIZER_CONFIG[@]}" \
            "${PARALLEL_CONFIG[@]}" \
            "${MODEL_CONFIG[@]}" \
            "${CKPT_AND_LOGGING_CONFIG[@]}"
        echo "======================================"
        echo "Dry run complete. Resolved config: ${CONFIG_DUMP}"
        echo "======================================"
        ;;

    pretrain)
        TORCHRUN_ARGS=(
            --nnodes=${NNODES}
            --nproc_per_node=${GPUS}
            --master_addr=${MASTER_ADDR}
            --master_port=${MASTER_PORT}
        )
        RECIPE_ARGS=(
            ${MEGATRON_PATH}/scripts/training/run_recipe.py
            --recipe ${RECIPE}
            --mode ${MODE}
            ${DATA_CONFIG[@]}
            ${TRAIN_CONFIG[@]}
            ${OPTIMIZER_CONFIG[@]}
            ${PARALLEL_CONFIG[@]}
            ${MODEL_CONFIG[@]}
            ${CKPT_AND_LOGGING_CONFIG[@]}
        )

        if [[ $PROFILING == "torch" ]]; then
            RECIPE_ARGS+=(${PROFILING_CONFIG[@]})
        fi

        if (( NNODES == 1 )); then
            source ${BRIDGE_ENV_SCRIPT}
            torchrun "${TORCHRUN_ARGS[@]}" "${RECIPE_ARGS[@]}" 2>&1 | tee "${SAVE_LOG}"
        else
            TORCHRUN_QUOTED="$(printf '%q ' "${TORCHRUN_ARGS[@]}")"
            RECIPE_QUOTED="$(printf '%q ' "${RECIPE_ARGS[@]}")"
            REMOTE_CMD="torchrun --node_rank=\${OMPI_COMM_WORLD_RANK} ${TORCHRUN_QUOTED} ${RECIPE_QUOTED}"

            mpirun -np ${NNODES} --hostfile ${HOSTFILE_SLOTS} \
                --allow-run-as-root \
                --bind-to none \
                --output :raw \
                --mca plm_rsh_args "-p ${PORT}" \
                "${env_args[@]}" \
                bash -c "
                source ${BRIDGE_ENV_SCRIPT} && \
                ${REMOTE_CMD}" 2>&1 | tee "${SAVE_LOG}"
        fi
        echo "======================================"
        echo "Training finished. Checkpoints: ${SAVE_DIR}"
        echo "======================================"
        ;;

    *)
        echo "ERROR: unknown mode '${MODE}'."
        exit 1
        ;;
esac