# credit-modal-planning

Megatron-LM Llama smoke-test on Modal — single-node and multi-node, in two
self-contained shell scripts. Useful for burning down GPU credits on real
training-stack validation without writing any infra of your own.

## Setup

```bash
pip install modal
modal token set --token-id ak-... --token-secret as-... --profile=<name>
modal profile activate <name>
```

## Run

```bash
./run_1node.sh                 # 1 H100, 5 iters, no ckpt
./run_1node.sh 8               # 8 H100 single node
./run_1node.sh 8 B200          # 8 B200 single node

./run_2node.sh                 # 2 nodes × 8 H100 = 16 H100 (Modal multi-node beta)
./run_2node.sh B200            # 2 nodes × 8 B200 = 16 B200
```

First run pulls NVIDIA NGC PyTorch container + clones Megatron-LM (~7 min,
cached after). Subsequent runs cold-start in ~2 min.

## Override anything

```bash
TRAIN_ITERS=1 NUM_LAYERS=8 SEQ_LEN=4096 ./run_1node.sh 8
TP=2 PP=1 ./run_1node.sh 4                     # tensor parallel
SAVE_CKPT=1 ./run_1node.sh 1                   # persist ckpt to ./checkpoints/
```

Pass-through env vars: `NUM_LAYERS`, `TRAIN_ITERS`, `SEQ_LEN`, `TP`, `PP`,
`HIDDEN`, `FFN_HIDDEN`, `NUM_HEADS`, `NUM_KV_HEADS`, `MICRO_BS`, `GBS`,
`VOCAB_SIZE`, `LR_WARMUP_ITERS`, `NGC_TAG`, `MEGATRON_REF`.

## What it trains

A Llama-3.1-8B-shaped architecture (truncated to 4 layers by default, 1.92B
params), random init, mock data via Megatron's `--mock-data`. Validates the
training stack — not real training.

## Cost / cleanup

| Script | First run | Cached |
|---|---|---|
| `./run_1node.sh 1` | ~10 min ≈ $0.66 | ~2 min ≈ $0.13 |
| `./run_1node.sh 8` | ~10 min ≈ $5 | ~3 min ≈ $1.6 |
| `./run_2node.sh` (16x H100) | ~10 min ≈ $10 | ~5 min ≈ $5 |

Both scripts auto-stop the container, delete the Modal volume on exit
(success or failure), and write logs to `./logs/`. `run_2node.sh` uses
`modal run --detach` so a local disconnect doesn't kill the run; the app
id is saved to `./logs/last_run_2node_app_id.txt` for manual recovery.

Verify nothing leaked:

```bash
modal app list      # nothing should be "running"
modal volume list   # no llama-megatron-* volumes
```
