#!/bin/bash
# Resolve script directory for reliable relative paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Ensure repo root is on PYTHONPATH so imports like 'utils' work.
export PYTHONPATH="${ROOT_DIR}:${PYTHONPATH:-}"

# =============================================================================
# run_dawn_maniskill.sh - task-specific DAWN launcher for ManiSkill
# Usage: bash online_dawn/run_dawn_maniskill.sh <Peg|Turn|Push> [additional args...]
# Example: bash online_dawn/run_dawn_maniskill.sh Peg --seed 0 --exp-name Peg_seed0
# =============================================================================

TASK_NAME=$1
shift

case $TASK_NAME in
    "Peg")
        ENV_ID="PegInsertionSide-v2"
        BASE_POLICY_CKPT="checkpoints/diffusion_PegInsertionSide/checkpoints/best.pt"
        TOTAL_TIMESTEPS=1000000
        TASK_RES_SCALE=0.1
        TASK_GAMMA=0.97
        ;;
    "Turn")
        ENV_ID="TurnFaucet-v2"
        BASE_POLICY_CKPT="checkpoints/diffusion_TurnFaucet/checkpoints/best.pt"
        TOTAL_TIMESTEPS=1000000
        TASK_RES_SCALE=0.1
        TASK_GAMMA=0.97
        ;;
    "Push")
        ENV_ID="PushChair-v2"
        BASE_POLICY_CKPT="checkpoints/diffusion_PushChair/checkpoints/best.pt"
        TOTAL_TIMESTEPS=1000000
        TASK_RES_SCALE=0.2
        TASK_GAMMA=0.9
        ;;
    *)
        echo "Unknown task: $TASK_NAME"
        echo "Available tasks: Peg, Turn, Push"
        exit 1
        ;;
esac

COMMON_ARGS="
    --env-id $ENV_ID
    --base-policy-ckpt $BASE_POLICY_CKPT
    --total-timesteps $TOTAL_TIMESTEPS
    --learning-starts 20000
    --gamma $TASK_GAMMA
    --res-scale $TASK_RES_SCALE
    --sac-alpha 0.01
    --autotune True
    --warmup-strategy none
    --use-anchor True
    --prog-explore 0
    --critic-warmup-updates 0
    --output-dir output/dawn
"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${ROOT_DIR}/logs"
mkdir -p "${LOG_DIR}"
LOG_FILE="${LOG_DIR}/${TIMESTAMP}_${TASK_NAME}.log"

{
  echo "=========================================="
  echo "Task: $TASK_NAME"
  echo "Env: $ENV_ID"
  echo "Additional args: $@"
  echo "Log file: ${LOG_FILE}"
  echo "Timestamp: ${TIMESTAMP}"
  echo "=========================================="
} > "${LOG_FILE}"

echo "Launching ${TASK_NAME}, logging to ${LOG_FILE}"
python "$SCRIPT_DIR/pi_dec_diffusion_maniskill2_dawn.py" $COMMON_ARGS "$@" >> "${LOG_FILE}" 2>&1
