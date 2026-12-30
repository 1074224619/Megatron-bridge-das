#!/bin/bash
# ==============================================================================
# Qwen3.5 TEXT-ONLY pretrain smoke test (mpirun + torchrun)
# ==============================================================================

set -euo pipefail
CURRENT_DIR=$( cd $( dirname $0 ) && pwd )
MEGATRON_PATH=$( dirname $( dirname ${CURRENT_DIR}))
BRIDGE_ENV_SCRIPT="${BRIDGE_ENV_SCRIPT:-${MEGATRON_PATH}/env/env.sh}" # cluster env script (NCCL/IB vars, PYTHONPATH, HCU recipe registration); override with --env BRIDGE_ENV_SCRIPT=<path>

# default env
PORT=${PORT:-12345} # Set the SSH port by running /usr/sbin/sshd -p <port> inside the Docker container on each node. For example: /usr/sbin/sshd -p 12345
export LOCAL_HF_PATH=${LOCAL_HF_PATH:-/path/to/Qwen3.5-35B-A3B}
export NVTE_USE_HIPBLASLT_GROUPEDGEMM=1
export GPU_MAX_HW_QUEUES=10

# ===================================== Launch Mode =====================================
RECIPE=${1:-}
MODE=${2:-}
HOSTFILE=${3:-}
NODES=${4:-}
PROFILING="" # If you want to profiling, please set this var to torch

RED="\033[31m"
YELLOW="\033[33m"
RESET="\033[0m"

# Discover supported recipes from the qwen35 module
SUPPORTED_RECIPES=(
    qwen35_text_0_8b_pretrain_8gpu_bw1000_bf16_config
    qwen35_text_2b_pretrain_8gpu_bw1000_bf16_config
    qwen35_text_4b_pretrain_8gpu_bw1000_bf16_config
    qwen35_text_9b_pretrain_8gpu_bw1000_bf16_config
    qwen35_text_27b_pretrain_32gpu_bw1000_bf16_config
    qwen35_text_35b_a3b_pretrain_32gpu_bw1000_bf16_config
    qwen35_text_122b_a10b_pretrain_128gpu_bw1000_bf16_config
    qwen35_text_397b_a17b_pretrain_384gpu_bw1000_bf16_config
    qwen35_text_0_8b_pretrain_8gpu_bw1100_bf16_config
    qwen35_text_2b_pretrain_8gpu_bw1100_bf16_config
    qwen35_text_4b_pretrain_8gpu_bw1100_bf16_config
    qwen35_text_9b_pretrain_8gpu_bw1100_bf16_config
    qwen35_text_27b_pretrain_8gpu_bw1100_bf16_config
    qwen35_text_35b_a3b_pretrain_16gpu_bw1100_bf16_config
)

# Validate RECIPE argument
if [[ -z ${RECIPE} || ! " ${SUPPORTED_RECIPES[*]} " == *" ${RECIPE} "* ]]; then
    echo -e "${RED}ERROR: missing or unsupported recipe argument.${RESET}"
    echo -e "${YELLOW}Supported recipes:${RESET}"
    printf "  - %s\n" "${SUPPORTED_RECIPES[@]}"
    echo ""
    echo "Usage: $0 <RECIPE> <MODE> [HOSTFILE] [NODES]"
    echo "  MODE: dryrun | train"
    exit 1
fi

# ===================================== Multi-node Topology =====================================
if [[ ${RECIPE} == *bw1300* ]]; then
    GPUS=${GPUS:-4}
else
    GPUS=${GPUS:-8}
fi
MASTER_ADDR=127.0.0.1
MASTER_PORT=29508

# NNODES comes from the hostfile line count, or $4, or 1.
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
# Only the multi-node mpirun branch below uses this file; single-node runs have
# no hostfile at all, and feeding grep an empty HOSTFILE would make it exit 1
# and kill the script under `set -euo pipefail`.
HOSTFILE_SLOTS=${CURRENT_DIR}/hostfile_slots
if [[ -n ${HOSTFILE} ]]; then
    grep -ve '^[[:space:]]*$' "${HOSTFILE}" | sed -n "1,${NNODES}p" | awk '{print $1" slots=1"}' > "${HOSTFILE_SLOTS}"
fi
WORLD_GPUS=$((NNODES * GPUS))

# ===================================== Data Config =====================================
case "${RECIPE}" in
    qwen35_text_0_8b_pretrain_8gpu_bw1000_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_2b_pretrain_8gpu_bw1000_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_4b_pretrain_8gpu_bw1000_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=2; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_9b_pretrain_8gpu_bw1000_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=2; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_27b_pretrain_32gpu_bw1000_bf16_config) SEQ_LENGTH=8192; GLOBAL_BATCH_SIZE=128; TRAIN_ITERS=10; TP_DEFAULT=4; CONTEXT_PARALLEL=1; PP_DEFAULT=4; EP_DEFAULT=1 ;;
    qwen35_text_35b_a3b_pretrain_32gpu_bw1000_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=4; EP_DEFAULT=8 ;;
    qwen35_text_122b_a10b_pretrain_128gpu_bw1000_bf16_config) SEQ_LENGTH=6144; GLOBAL_BATCH_SIZE=320; TRAIN_ITERS=6; TP_DEFAULT=4; CONTEXT_PARALLEL=1; PP_DEFAULT=4; EP_DEFAULT=16 ;;
    qwen35_text_397b_a17b_pretrain_384gpu_bw1000_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=512; TRAIN_ITERS=6; TP_DEFAULT=4; CONTEXT_PARALLEL=1; PP_DEFAULT=6; EP_DEFAULT=32 ;;
    qwen35_text_0_8b_pretrain_8gpu_bw1100_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_2b_pretrain_8gpu_bw1100_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_4b_pretrain_8gpu_bw1100_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_9b_pretrain_8gpu_bw1100_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=1 ;;
    qwen35_text_27b_pretrain_8gpu_bw1100_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=2; CONTEXT_PARALLEL=1; PP_DEFAULT=2; EP_DEFAULT=1 ;;
    qwen35_text_35b_a3b_pretrain_16gpu_bw1100_bf16_config) SEQ_LENGTH=4096; GLOBAL_BATCH_SIZE=64; TRAIN_ITERS=10; TP_DEFAULT=1; CONTEXT_PARALLEL=1; PP_DEFAULT=1; EP_DEFAULT=8 ;;
esac
# dataset.blend=null selects the in-memory mock GPT dataset.
DATASET_BLEND=null

DATA_CONFIG=(
    dataset.seq_length=${SEQ_LENGTH}
    dataset.blend=${DATASET_BLEND}
)

# ===================================== Train Config =====================================
MICRO_BATCH_SIZE=1

TRAIN_CONFIG=(
    train.train_iters=${TRAIN_ITERS}
    train.global_batch_size=${GLOBAL_BATCH_SIZE}
    train.micro_batch_size=${MICRO_BATCH_SIZE}
)

# ===================================== Optimizer Config =====================================
OPTIMIZER_CONFIG=(
    # optimizer.optimizer=adam
)

# ===================================== Parallel Config =====================================
TP="${TENSOR_PARALLEL:-${TP_DEFAULT}}"
PP="${PIPELINE_PARALLEL:-${PP_DEFAULT}}"
EP="${EXPERT_PARALLEL:-${EP_DEFAULT}}"
ETP="${EXPERT_TENSOR_PARALLEL:-1}"
CP="${CONTEXT_PARALLEL:-1}"

PARALLEL_CONFIG=(
    model.tensor_model_parallel_size=${TP}
    model.pipeline_model_parallel_size=${PP}
    model.expert_model_parallel_size=${EP}
    model.expert_tensor_parallel_size=${ETP}
    model.context_parallel_size=${CP}
)

if [[ ${RECIPE} == qwen35_text_27b_pretrain_8gpu_bw1000_bf16_config ]]; then
    PARALLEL_CONFIG+=(model.num_layers_in_first_pipeline_stage=17 model.num_layers_in_last_pipeline_stage=11)
fi

# ===================================== Model Config =====================================
MODEL_CONFIG=(
    model.seq_length=${SEQ_LENGTH}
    model.sequence_parallel=true
    model.init_method_std=0.006
    model.cuda_graph_impl=none
    comm_overlap.tp_comm_overlap=false
    model.bias_activation_fusion=true
    ddp.overlap_grad_reduce=true
    ddp.use_distributed_optimizer=true
    ddp.overlap_param_gather=true
    model.moe_router_fusion=true
    model.moe_permute_fusion=true
    model.moe_router_force_load_balancing=true
    model.moe_grouped_gemm=true
)

# ===================================== Checkpoint & Logging Config =====================================
SAVE_DIR=${CURRENT_DIR}/${RECIPE}_tp${TP}_pp${PP}_ep${EP}_cp${CP}
CONFIG_DUMP=${SAVE_DIR}/${RECIPE}.yaml

CKPT_AND_LOGGING_CONFIG=(
    checkpoint.load=null
    checkpoint.save=null
    checkpoint.save_interval=100
    logger.log_interval=1
    logger.logging_level=40
    logger.log_throughput=true
    logger.tensorboard_dir=${SAVE_DIR}/tb_logs
    logger.save_config_filepath=${CONFIG_DUMP}
)

# ===================================== Profiler Config =====================================
PROFILING_CONFIG=(
    profiling.use_pytorch_profiler=true
    profiling.profile_ranks=[0,$(( WORLD_GPUS - 1 ))]
    profiling.profile_step_start=5
    profiling.profile_step_end=6
    profiling.pytorch_profiler_collect_callstack=true
)

# ===================================== Summary =====================================
mkdir -p "${SAVE_DIR}/train_logs"
echo "======================================"
echo -e "${YELLOW}Qwen3.5 text-only pretrain${RESET}"
echo "======================================"
echo "Mode:        ${MODE}"
echo "Profiling:   ${PROFILING:-off}"
echo "Recipe:      ${RECIPE}"
echo "Nodes:       ${NNODES}"
echo "GPUs:        ${GPUS}/node, $((NNODES * GPUS)) total   (TP=${TP}, PP=${PP}, EP=${EP})"
echo "Iters:       ${TRAIN_ITERS}"
echo "GBS/MBS:     ${GLOBAL_BATCH_SIZE} / ${MICRO_BATCH_SIZE}"
echo "Seq length:  ${SEQ_LENGTH}"
echo "Save dir:    ${SAVE_DIR}"
echo "Dataset:     mock (dataset.blend=${DATASET_BLEND})"
echo "Master:      ${MASTER_ADDR}:${MASTER_PORT}"
echo "======================================"

# ===================================== Execution =====================================
cd ${MEGATRON_PATH}/3rdparty/Megatron-Bridge
./scripts/switch_mcore.sh main
cd ${CURRENT_DIR}

env_args=(
    -x PATH
    -x LD_LIBRARY_PATH
    -x LOCAL_HF_PATH
    -x GPU_MAX_HW_QUEUES
    -x NVTE_USE_HIPBLASLT_GROUPEDGEMM
    -x MASTER_ADDR=${MASTER_ADDR}
    -x MASTER_PORT=${MASTER_PORT}
)
SAVE_LOG=${SAVE_DIR}/train_logs/mpi_$(date +%F-%H%M).log

case "${MODE}" in
    dryrun)
        # shellcheck source=/dev/null
        source /opt/dtk/env.sh
        # shellcheck source=/dev/null
        source "${BRIDGE_ENV_SCRIPT}"
        python ${MEGATRON_PATH}/run_recipe.py \
            --recipe ${RECIPE} \
            --mode pretrain \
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

    train)
        TORCHRUN_ARGS=(
            --nnodes=${NNODES}
            --nproc_per_node=${GPUS}
            --master_addr=${MASTER_ADDR}
            --master_port=${MASTER_PORT}
        )
        RECIPE_ARGS=(
            ${MEGATRON_PATH}/run_recipe.py
            --recipe ${RECIPE}
            --mode pretrain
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
            # shellcheck source=/dev/null
            source /opt/dtk/env.sh
            # shellcheck source=/dev/null
            source "${BRIDGE_ENV_SCRIPT}"
            torchrun "${TORCHRUN_ARGS[@]}" "${RECIPE_ARGS[@]}" 2>&1 | tee "${SAVE_LOG}"
        else
            TORCHRUN_QUOTED="$(printf '%q ' "${TORCHRUN_ARGS[@]}")"
            RECIPE_QUOTED="$(printf '%q ' "${RECIPE_ARGS[@]}")"
            REMOTE_CMD="torchrun --node_rank=\${OMPI_COMM_WORLD_RANK} ${TORCHRUN_QUOTED} ${RECIPE_QUOTED}"

            mpirun -np ${NNODES} --hostfile ${HOSTFILE_SLOTS} \
                --allow-run-as-root \
                --bind-to none \
                --mca plm_rsh_no_tree_spawn 1 \
                --mca plm_rsh_args "-p ${PORT}" \
                "${env_args[@]}" \
                bash -c "
                source /opt/dtk/env.sh && \
                source ${BRIDGE_ENV_SCRIPT} && \
                ${REMOTE_CMD}" 2>&1 | tee "${SAVE_LOG}"
        fi
        echo "======================================"
        echo "Training finished. Checkpoints: ${SAVE_DIR}"
        echo "======================================"
        ;;

    *)
        echo -e "${RED}ERROR: unknown mode '${MODE}'. Use 'dryrun' or 'train'.${RESET}" >&2
        exit 1
        ;;
esac