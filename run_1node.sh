#!/usr/bin/env bash
# run_1node.sh — Megatron-LM Llama smoke test on one Modal node.
#
# Self-contained. Generates a temp Modal app + in-container training script,
# runs them, and (always) cleans up.
#
# Usage:
#   ./run_1node.sh                               # 1 GPU H100 (defaults)
#   ./run_1node.sh 1                             # 1 GPU H100
#   ./run_1node.sh 8                             # 8 GPUs H100
#   ./run_1node.sh 8 B200                        # 8 GPUs B200
#   TRAIN_ITERS=1 SAVE_CKPT=1 ./run_1node.sh 1   # 1 step + persist ckpt locally
#
# Env vars:
#   SAVE_CKPT=1     mount a Modal Volume, save the checkpoint, pull it to ./checkpoints/, delete the volume
#   LOG_DIR=...     where to write training logs (default ./logs)
#   CKPT_DIR=...    where to pull the checkpoint to (default ./checkpoints)
#   NUM_LAYERS  TRAIN_ITERS  SEQ_LEN  TP  PP  NGC_TAG  MEGATRON_REF   (pass-through)
#
# Always:
#   - tees `modal run` output to LOG_DIR/run_1node_<timestamp>.log
#   - on exit (success or failure), prints `modal app list` so you can see if
#     anything is still consuming GPU time on the workspace
#
# Cost (H100 list ~$3.95/GPU/hr):
#   first run ~10 min for image build (~$0.66 for 1 GPU, ~$5 for 8 GPUs)
#   cached    ~2-3 min  (1 GPU ≈ $0.13, 8 GPUs ≈ $1.58)
#
# Setup (one-time):
#   pip install modal
#   modal token set --token-id ak-... --token-secret as-... --profile=<name>
#   modal profile activate <name>

set -euo pipefail

NUM_GPUS=${1:-1}
GPU_TYPE=${2:-H100}
SAVE_CKPT=${SAVE_CKPT:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${LOG_DIR:-$SCRIPT_DIR/logs}"
CKPT_DIR="${CKPT_DIR:-$SCRIPT_DIR/checkpoints}"

# ---------- pre-flight ----------
command -v modal >/dev/null 2>&1 || {
  echo "ERROR: modal CLI not found. Install with: pip install modal" >&2
  exit 1
}
WORKSPACE=$(modal profile current 2>/dev/null) || {
  cat >&2 <<'EOF'
ERROR: no Modal profile active. One-time setup:
  modal token set --token-id ak-... --token-secret as-... --profile=<name>
  modal profile activate <name>
Get tokens at https://modal.com/settings/tokens
EOF
  exit 1
}

mkdir -p "$LOG_DIR"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/run_1node_${TIMESTAMP}.log"
VOL_NAME="llama-megatron-1node-${TIMESTAMP}-$$"

cat | tee "$LOG_FILE" <<EOF
==> Modal Megatron-LM 1-node smoke test
    workspace : $WORKSPACE   <-- this account will be billed
    GPU       : $GPU_TYPE x $NUM_GPUS
    layers    : ${NUM_LAYERS:-4}    iters: ${TRAIN_ITERS:-5}    seq_len: ${SEQ_LEN:-2048}
    parallel  : TP=${TP:-1} PP=${PP:-1}
    save_ckpt : $SAVE_CKPT (vol: $VOL_NAME)
    log_file  : $LOG_FILE
    ckpt_dir  : $CKPT_DIR

EOF

# ---------- temp working dir + cleanup ----------
WORKDIR=$(mktemp -d)
# Trap cleans up regardless of how we exit (success, error, Ctrl-C). The
# main flow `modal volume delete`s on the success path; this trap is
# belt-and-suspenders for the failure path so we don't leave orphan
# volumes lying around in the workspace.
trap '
  rm -rf "$WORKDIR"
  if [ "$SAVE_CKPT" = "1" ] && [ -n "${VOL_NAME:-}" ]; then
    echo "==> Force-cleanup volume $VOL_NAME (no-op if already deleted)" | tee -a "$LOG_FILE"
    modal volume delete "$VOL_NAME" --yes 2>&1 | tee -a "$LOG_FILE" || true
  fi
  echo "==> Cleanup check: any apps still running?" | tee -a "$LOG_FILE"
  modal app list 2>&1 | tee -a "$LOG_FILE" || true
' EXIT

# in-container training script
cat > "$WORKDIR/train_megatron.sh" <<'TRAIN_SH'
#!/usr/bin/env bash
set -euo pipefail
NPROC=${NPROC:-1}
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
MASTER_ADDR=${MASTER_ADDR:-}
MASTER_PORT=${MASTER_PORT:-29500}
TP=${TP:-1}
PP=${PP:-1}
NUM_LAYERS=${NUM_LAYERS:-4}
HIDDEN=${HIDDEN:-4096}
FFN_HIDDEN=${FFN_HIDDEN:-14336}
NUM_HEADS=${NUM_HEADS:-32}
NUM_KV_HEADS=${NUM_KV_HEADS:-8}
SEQ_LEN=${SEQ_LEN:-2048}
MICRO_BS=${MICRO_BS:-1}
TRAIN_ITERS=${TRAIN_ITERS:-5}
VOCAB_SIZE=${VOCAB_SIZE:-128256}
MEGATRON_DIR=${MEGATRON_DIR:-/opt/Megatron-LM}
SAVE_DIR=${SAVE_DIR:-}
LR_WARMUP_ITERS=${LR_WARMUP_ITERS:-0}   # default 0; Megatron asserts warmup < train_iters

WORLD_GPUS=$(( NPROC * NNODES ))
DP=$(( WORLD_GPUS / (TP * PP) ))
GBS=${GBS:-$(( DP * MICRO_BS ))}

if [ "$NNODES" -gt 1 ]; then
  [ -n "$MASTER_ADDR" ] || { echo "ERROR: NNODES > 1 but MASTER_ADDR empty" >&2; exit 2; }
  RDZV=( --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node="$NPROC" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" )
else
  RDZV=( --standalone --nproc-per-node="$NPROC" )
fi

# checkpoint flags: only enable saving if SAVE_DIR is set (model weights only,
# skip optimizer/RNG state to keep ckpt small for the smoke test).
if [ -n "$SAVE_DIR" ]; then
  SAVE_FLAGS=( --save "$SAVE_DIR" --save-interval 1 --no-save-optim --no-save-rng )
else
  SAVE_FLAGS=( --save-interval 100000 )
fi

# Megatron requires this when using tensor / context parallelism (it asserts
# at startup if TP > 1 and the var isnt 1). Always set it; harmless when TP=1.
export CUDA_DEVICE_MAX_CONNECTIONS=1

echo "==> Megatron: NNODES=$NNODES NODE_RANK=$NODE_RANK NPROC=$NPROC TP=$TP PP=$PP DP=$DP TOTAL=$WORLD_GPUS"
echo "==> SAVE_DIR=${SAVE_DIR:-<disabled>}"

cd "$MEGATRON_DIR"
torchrun "${RDZV[@]}" pretrain_gpt.py \
  --use-mcore-models --transformer-impl transformer_engine \
  --tensor-model-parallel-size "$TP" --pipeline-model-parallel-size "$PP" \
  --num-layers "$NUM_LAYERS" --hidden-size "$HIDDEN" --ffn-hidden-size "$FFN_HIDDEN" \
  --num-attention-heads "$NUM_HEADS" --group-query-attention --num-query-groups "$NUM_KV_HEADS" \
  --seq-length "$SEQ_LEN" --max-position-embeddings 8192 \
  --micro-batch-size "$MICRO_BS" --global-batch-size "$GBS" \
  --train-iters "$TRAIN_ITERS" \
  --lr 3e-4 --min-lr 3e-5 --lr-warmup-iters "$LR_WARMUP_ITERS" --weight-decay 0.1 --clip-grad 1.0 \
  --bf16 --swiglu --normalization RMSNorm --norm-epsilon 1e-5 \
  --position-embedding-type rope --rotary-base 500000 --rotary-percent 1.0 \
  --untie-embeddings-and-output-weights --disable-bias-linear \
  --attention-dropout 0.0 --hidden-dropout 0.0 \
  --tokenizer-type NullTokenizer --vocab-size "$VOCAB_SIZE" --mock-data \
  --log-interval 1 --eval-iters 0 --eval-interval 100000 \
  --no-load-optim --no-load-rng \
  "${SAVE_FLAGS[@]}"

echo "==> Done."
TRAIN_SH

# Build a Python dict of training overrides from this shell's env, so that
# `TRAIN_ITERS=1 ./run_1node.sh ...` actually reaches the container (Modal
# does NOT auto-forward local env vars to the function's runtime env).
PASSTHROUGH_PYDICT=""
for var in NUM_LAYERS TRAIN_ITERS SEQ_LEN TP PP HIDDEN FFN_HIDDEN NUM_HEADS NUM_KV_HEADS MICRO_BS GBS VOCAB_SIZE; do
  val="${!var:-}"
  [ -n "$val" ] && PASSTHROUGH_PYDICT+="\"$var\": \"$val\", "
done

# Modal app — vars from this shell are interpolated into the heredoc.
cat > "$WORKDIR/app.py" <<APP_PY
import os, subprocess
import modal

GPU_TYPE = "$GPU_TYPE"
NUM_GPUS = $NUM_GPUS
SAVE_CKPT = bool(int("$SAVE_CKPT"))
VOL_NAME = "$VOL_NAME"
NGC_TAG = os.environ.get("NGC_TAG", "25.01-py3")
MEGATRON_REF = os.environ.get("MEGATRON_REF", "main")
PASSTHROUGH_ENV = {$PASSTHROUGH_PYDICT}

app = modal.App("llama-megatron-1node")

image = (
    modal.Image.from_registry(f"nvcr.io/nvidia/pytorch:{NGC_TAG}")
    .apt_install("git", "make")
    .run_commands(
        "cd /opt && git clone https://github.com/NVIDIA/Megatron-LM.git",
        f"cd /opt/Megatron-LM && git checkout {MEGATRON_REF}",
        # Pre-build the C++ dataset helpers. JIT-compiling on first use
        # writes the .so to one node's local filesystem only, breaking
        # multi-node runs (other nodes see ModuleNotFoundError).
        "cd /opt/Megatron-LM/megatron/core/datasets && make",
    )
    .pip_install("nltk", "sentencepiece", "einops")
    .add_local_file("train_megatron.sh", remote_path="/root/train_megatron.sh")
)

if SAVE_CKPT:
    volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)
    VOLUMES = {"/ckpts": volume}
else:
    volume = None
    VOLUMES = {}

@app.function(image=image, gpu=f"{GPU_TYPE}:{NUM_GPUS}", volumes=VOLUMES, timeout=30 * 60)
def train_1node():
    env = os.environ.copy()
    env.update(PASSTHROUGH_ENV)        # user-set vars from the local shell
    env.update({                       # vars the launcher controls
        "NPROC": str(NUM_GPUS),
        "NNODES": "1",
        "MEGATRON_DIR": "/opt/Megatron-LM",
    })
    if SAVE_CKPT:
        env["SAVE_DIR"] = "/ckpts"
    subprocess.run(["bash", "/root/train_megatron.sh"], env=env, check=True)
    if SAVE_CKPT:
        volume.commit()

@app.local_entrypoint()
def run():
    train_1node.remote()
APP_PY

cd "$WORKDIR"
echo "==> Launching modal run (output -> $LOG_FILE)" | tee -a "$LOG_FILE"
modal run app.py::run 2>&1 | tee -a "$LOG_FILE"

# ---------- pull ckpt + delete volume ----------
if [ "$SAVE_CKPT" = "1" ]; then
  mkdir -p "$CKPT_DIR"
  echo "==> Pulling checkpoint from volume $VOL_NAME -> $CKPT_DIR" | tee -a "$LOG_FILE"
  if modal volume get "$VOL_NAME" / "$CKPT_DIR/" 2>&1 | tee -a "$LOG_FILE"; then
    echo "==> Deleting Modal volume $VOL_NAME" | tee -a "$LOG_FILE"
    modal volume delete "$VOL_NAME" --yes 2>&1 | tee -a "$LOG_FILE" || \
      echo "WARN: 'modal volume delete' failed; clean up with: modal volume delete $VOL_NAME --yes" | tee -a "$LOG_FILE"
  else
    echo "WARN: ckpt pull failed; volume $VOL_NAME left intact, retry with: modal volume get $VOL_NAME / $CKPT_DIR/" | tee -a "$LOG_FILE"
  fi
fi

echo "==> Done. Log: $LOG_FILE  Ckpts: $CKPT_DIR" | tee -a "$LOG_FILE"
