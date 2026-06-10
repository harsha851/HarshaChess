"""
train.py
Entry point for Sophia RL training.

Quick start:
    python train.py                          # default settings
    python train.py --fast                   # fast/debug mode (few sims)
    python train.py --checkpoint ckpt.pt     # resume from checkpoint
    python train.py --iterations 200         # longer run

The trainer logs JSON metrics to data/training_log.jsonl which the
dashboard server reads in real time.
"""

import argparse
import json
import time
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from ml.training.trainer import Trainer


def parse_args():
    p = argparse.ArgumentParser(description="Train Sophia chess engine with RL")
    p.add_argument("--iterations",   type=int,   default=100,    help="Number of RL iterations")
    p.add_argument("--games",        type=int,   default=25,     help="Self-play games per iteration")
    p.add_argument("--sims",         type=int,   default=400,    help="MCTS simulations per move")
    p.add_argument("--filters",      type=int,   default=128,    help="Conv filters in ResNet body")
    p.add_argument("--blocks",       type=int,   default=10,     help="Residual blocks")
    p.add_argument("--batch",        type=int,   default=512,    help="Training batch size")
    p.add_argument("--lr",           type=float, default=1e-3,   help="Learning rate")
    p.add_argument("--checkpoint",   type=str,   default=None,   help="Path to resume from")
    p.add_argument("--device",       type=str,   default="auto", help="cuda / mps / cpu / auto")
    p.add_argument("--fast",         action="store_true",        help="Fast debug mode (sims=50, games=5)")
    return p.parse_args()


def main():
    args = parse_args()

    if args.fast:
        args.sims  = 50
        args.games = 5
        args.iterations = 10
        print("[train.py] Fast/debug mode enabled")

    trainer = Trainer(
        checkpoint_dir       = "checkpoints",
        log_dir              = "runs",
        num_filters          = args.filters,
        num_res_blocks       = args.blocks,
        games_per_iteration  = args.games,
        num_simulations      = args.sims,
        batch_size           = args.batch,
        learning_rate        = args.lr,
        device               = args.device,
    )

    if args.checkpoint:
        trainer.load_checkpoint(args.checkpoint)

    # Monkey-patch trainer to also log JSON for the dashboard
    _orig_run_training = trainer._run_training.__func__

    def _patched_training(self):
        _orig_run_training(self)
        # Append to JSONL log after each training phase
        log_entry = {
            "iteration":   self.iteration,
            "total_games": self.total_games,
            "buffer_size": len(self.buffer),
            "timestamp":   time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        os.makedirs("data", exist_ok=True)
        with open("data/training_log.jsonl", "a") as f:
            f.write(json.dumps(log_entry) + "\n")

    import types
    trainer._run_training = types.MethodType(_patched_training, trainer)

    trainer.run(num_iterations=args.iterations)


if __name__ == "__main__":
    main()
