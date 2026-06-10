# Sophia RL — Chess Engine with Reinforcement Learning

An extension of the [Sophia](https://github.com/your-fork) chess engine that adds a full **AlphaZero-style RL training pipeline** in PyTorch, with the trained network integrated back into the C engine for fast inference.

---

## Architecture

```
sophia-rl/
├── ml/
│   ├── models/
│   │   └── network.py          ← Policy + value network (ResNet, 128 filters, 10 blocks)
│   ├── training/
│   │   ├── self_play.py        ← MCTS-guided self-play game generation
│   │   ├── replay_buffer.py    ← Ring buffer storing (FEN, policy, value) triples
│   │   ├── trainer.py          ← Main RL training loop
│   │   └── elo_tracker.py      ← Benchmarks new weights vs old, computes ELO delta
│   └── utils/
│       └── board_encoder.py    ← Board → 19×8×8 tensor encoding
├── c_bridge/
│   ├── nn_eval.h               ← C header for NN evaluator
│   ├── nn_eval.c               ← Loads .nnue weights, runs value head in C
│   └── weight_exporter.py      ← PyTorch → .nnue binary export
├── dashboard/
│   ├── dashboard_server.py     ← Flask API serving training metrics
│   └── Dashboard.jsx           ← React live training dashboard
├── train.py                    ← Entry point
└── requirements.txt
```

---

## How it works

### 1. Board encoding (19 × 8 × 8)

| Planes | Meaning |
|--------|---------|
| 0–11   | One plane per piece type (PAWN_W → KING_B), matching Sophia's `PIECES` enum |
| 12     | Side to move (all-ones = WHITE) |
| 13–16  | Castling rights (K, Q, k, q) |
| 17     | En-passant file |
| 18     | Halfmove clock ÷ 100 |

### 2. Network (SophiaNet)

AlphaZero-style dual-head ResNet:
- **Stem**: 3×3 conv → BN → ReLU
- **Body**: 10 residual blocks (each: 2× conv-BN-ReLU + skip)
- **Policy head**: 1×1 conv → flatten → FC → 4672 move logits
- **Value head**: 1×1 conv → flatten → FC(128) → FC(1) → tanh → [-1, +1]

Default: ~3M parameters.

### 3. Self-play with MCTS

Each game follows the AlphaZero recipe:
1. From each position, run N MCTS simulations (default 400)
2. Network guides MCTS via **prior probabilities** (policy head) and **value backups** (value head)
3. Dirichlet noise added at root for exploration
4. Move sampled from visit-count distribution (temperature annealed after move 30)
5. Game outcome propagated back as value targets

### 4. Training loss

```
L = policy_weight × KL(MCTS_dist || network_policy)
  + value_weight  × MSE(value_pred, game_outcome)
  - entropy_bonus × H(policy)
```

### 5. C engine integration

After training, export weights:
```bash
python -c "
from c_bridge.weight_exporter import export_from_checkpoint
export_from_checkpoint('checkpoints/sophia_rl_iter0100.pt', 'sophia.nnue')
"
```

Then rebuild Sophia with NN eval:
```bash
cd sophia-master/sophia-master/src
clang -DUSE_NN_EVAL uci.c ... ../../c_bridge/nn_eval.c -lm -o sophia_nn
```

---

## Quick start

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run training (debug/fast mode)
```bash
python train.py --fast
# 10 iterations, 5 games/iter, 50 MCTS sims — completes in minutes
```

### Full training
```bash
python train.py --iterations 200 --games 25 --sims 400
```

### Resume from checkpoint
```bash
python train.py --checkpoint checkpoints/sophia_rl_iter0050.pt
```

### Live training dashboard
```bash
# Terminal 1: start training
python train.py

# Terminal 2: start dashboard API
python dashboard/dashboard_server.py

# Open Dashboard.jsx as a React component — it connects to localhost:5050
```

---

## Key design decisions

**Why AlphaZero and not TD-learning?**  
AlphaZero's self-play loop is easier to implement correctly, produces stable gradients, and doesn't require a reward shaper. The main cost is MCTS being slower than pure rollouts — mitigated by keeping simulations low during training.

**Why keep the C engine?**  
The C alpha-beta search with transposition tables is orders of magnitude faster than Python MCTS at inference time. The trained network replaces only the leaf evaluation function — the search tree still prunes efficiently.

**Why 19 input planes (not AlphaZero's 119)?**  
AlphaZero stacks 8 history steps per side (112 planes). We use a single-step encoding for simplicity and faster training. History can be added as planes 19–42 later.

---

## Extending the project

| Idea | Where to edit |
|------|--------------|
| Add game history planes | `board_encoder.py` → `fen_to_tensor()`, update `NUM_INPUT_PLANES` |
| Bigger network | `train.py --filters 256 --blocks 20` |
| Faster self-play (parallel) | `self_play.py` → `self_play_worker()` with `multiprocessing.Pool` |
| Full body inference in C | `nn_eval.c` → `valueHeadForward()`, add stem + residual weights |
| Opening book integration | Inject book moves in `self_play.py:play_game()` first N moves |
| Endgame tablebases | Replace terminal detection in `self_play.py` with Syzygy probe |
