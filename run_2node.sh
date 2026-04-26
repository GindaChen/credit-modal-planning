#!/usr/bin/env bash
# run_2node.sh — Megatron-LM Llama smoke test across 2 Modal nodes (16 GPUs total).
#
# Self-contained. Generates a temp Modal app + in-container script, runs them
# via Modal's clustered functions (multi-node beta), and (always) cleans up.
#
# Usage:
#   ./run_2node.sh                               # 2 x 8 H100 = 16 H100
#   ./run_2node.sh B200                          # 2 x 8 B200 = 16 B200
#   TRAIN_ITERS=1 SAVE_CKPT=1 ./run_2node.sh     # 1 step + persist ckpt locally
#
# Modal multi-node constraint (beta, as of 2026-04): each node MUST have 8
# GPUs. Total = 2 x 8 = 16. See https://modal.com/docs/guide/multi-node-training
#
# Env vars:
#   SAVE_CKPT=1     mount a Modal Volume, save the (rank-0) checkpoint, pull to ./checkpoints/, delete the volume
#   LOG_DIR=...     where to write training logs (default ./logs)
#   CKPT_DIR=...    where to pull the checkpoint to (default ./checkpoints)
#   NUM_LAYERS  TRAIN_ITERS  SEQ_LEN  TP  PP  NGC_TAG  MEGATRON_REF   (pass-through)
#
# Cost (H100 list ~$3.95/GPU/hr, 16 GPUs total ≈ $63/hr):
#   first run ~10-15 min ≈ $10-16
#   cached    ~5 min     ≈ $5
#
# Setup (one-time):
#   pip install modal
#   modal token set --token-id ak-... --token-secret as-... --profile=<name>
#   modal profile activate <name>

set -euo pipefail

GPU_TYPE=${1:-H100}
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
LOG_FILE="$LOG_DIR/run_2node_${TIMESTAMP}.log"
VOL_NAME="llama-megatron-2node-${TIMESTAMP}-$$"

cat | tee "$LOG_FILE" <<EOF
==> Modal Megatron-LM 2-node smoke test (multi-node beta)
    workspace : $WORKSPACE   <-- this account will be billed
    GPU       : $GPU_TYPE    nodes: 2    GPUs/node: 8    TOTAL: 16
    layers    : ${NUM_LAYERS:-4}    iters: ${TRAIN_ITERS:-5}    seq_len: ${SEQ_LEN:-2048}
    parallel  : TP=${TP:-1} PP=${PP:-1}  (DP = 16 / TP / PP)
    save_ckpt : $SAVE_CKPT (vol: $VOL_NAME)
    log_file  : $LOG_FILE
    ckpt_dir  : $CKPT_DIR

EOF

# ---------- temp working dir + cleanup ----------
WORKDIR=$(mktemp -d)
APP_ID=""   # populated after `modal run --detach` succeeds
# Trap cleans up regardless of how we exit. Multi-node uses `modal run
# --detach` so the cloud app survives a local disconnect; the trap is what
# guarantees we still stop the app + delete the volume when our bash exits
# normally / on Ctrl-C / on failure.
trap '
  rm -rf "$WORKDIR"
  if [ -n "${APP_ID:-}" ]; then
    echo "==> Force-stop detached app $APP_ID (no-op if already done)" | tee -a "$LOG_FILE"
    modal app stop "$APP_ID" 2>&1 | tee -a "$LOG_FILE" || true
  fi
  if [ "$SAVE_CKPT" = "1" ] && [ -n "${VOL_NAME:-}" ]; then
    echo "==> Force-cleanup volume $VOL_NAME (no-op if already deleted)" | tee -a "$LOG_FILE"
    modal volume delete "$VOL_NAME" --yes 2>&1 | tee -a "$LOG_FILE" || true
  fi
  echo "==> Cleanup check: any apps still running?" | tee -a "$LOG_FILE"
  modal app list 2>&1 | tee -a "$LOG_FILE" || true
' EXIT

# in-container training script (intentionally duplicated with run_1node.sh
# so each .sh stays self-contained for sharing)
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

# Same env-passthrough trick as run_1node.sh — local shell vars don't reach
# the Modal container's runtime env unless we bake them in here.
PASSTHROUGH_PYDICT=""
for var in NUM_LAYERS TRAIN_ITERS SEQ_LEN TP PP HIDDEN FFN_HIDDEN NUM_HEADS NUM_KV_HEADS MICRO_BS GBS VOCAB_SIZE; do
  val="${!var:-}"
  [ -n "$val" ] && PASSTHROUGH_PYDICT+="\"$var\": \"$val\", "
done

# Modal app — uses @modal.experimental.clustered for true multi-node.
cat > "$WORKDIR/app.py" <<APP_PY
import os, subprocess
import modal
import modal.experimental

GPU_TYPE = "$GPU_TYPE"
SAVE_CKPT = bool(int("$SAVE_CKPT"))
VOL_NAME = "$VOL_NAME"
NGC_TAG = os.environ.get("NGC_TAG", "25.01-py3")
MEGATRON_REF = os.environ.get("MEGATRON_REF", "main")
PASSTHROUGH_ENV = {$PASSTHROUGH_PYDICT}

app = modal.App("llama-megatron-2node")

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

@app.function(image=image, gpu=f"{GPU_TYPE}:8", volumes=VOLUMES, timeout=45 * 60)
@modal.experimental.clustered(size=2)
def train_2node():
    info = modal.experimental.get_cluster_info()
    env = os.environ.copy()
    env.update(PASSTHROUGH_ENV)        # user-set vars from the local shell
    env.update({                       # vars the launcher controls
        "NPROC": "8",
        "NNODES": "2",
        "NODE_RANK": str(info.rank),
        "MASTER_ADDR": info.container_ips[0],
        "MASTER_PORT": "29500",
        "MEGATRON_DIR": "/opt/Megatron-LM",
    })
    if SAVE_CKPT:
        env["SAVE_DIR"] = "/ckpts"
    subprocess.run(["bash", "/root/train_megatron.sh"], env=env, check=True)
    if SAVE_CKPT and info.rank == 0:
        volume.commit()

@app.local_entrypoint()
def run():
    train_2node.remote()
APP_PY

cd "$WORKDIR"
echo "==> Submitting modal run --detach (multi-node = long-running; detach so a local disconnect doesn't kill it)" | tee -a "$LOG_FILE"

# `modal run --detach` blocks during image build then submits the cluster
# and exits. Capture its output so we can pull the app-id even if logs
# follow gets interrupted.
DETACH_OUT=$(modal run --detach app.py::run 2>&1)
echo "$DETACH_OUT" | tee -a "$LOG_FILE"
APP_ID=$(echo "$DETACH_OUT" | grep -oE 'ap-[A-Za-z0-9]+' | head -1)
if [ -z "$APP_ID" ]; then
  echo "ERROR: could not parse app-id from modal run output. Run did NOT start cleanly." >&2
  exit 1
fi
echo "$APP_ID" > "$LOG_DIR/last_run_2node_app_id.txt"
cat <<EOF | tee -a "$LOG_FILE"
==> Detached app id: $APP_ID
    saved to     : $LOG_DIR/last_run_2node_app_id.txt
    if this script dies, recover with:
        modal app logs $APP_ID            # stream remaining logs
        modal app stop $APP_ID            # stop the app
==> Following logs (returns when app exits)...
EOF
modal app logs "$APP_ID" 2>&1 | tee -a "$LOG_FILE" || true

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
