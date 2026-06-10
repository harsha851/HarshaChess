"""
trainer.py
Main RL training loop for Sophia.

Pipeline per iteration:
  1. Self-play   — generate N games using current network + MCTS
  2. Fill buffer — push all (fen, policy, value) into replay buffer
  3. Train       — sample minibatches, compute loss, update weights
  4. Benchmark   — pit new weights vs old weights for ELO delta
  5. Checkpoint  — save model if improved

Loss:
  L = alpha * policy_loss + value_loss - beta * entropy_bonus
  policy_loss: KL divergence between MCTS distribution and predicted probs
  value_loss:  MSE between predicted value and game outcome
  entropy_bonus: encourages exploration (small coefficient)
"""

import os
import time
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from ml.models.network import SophiaNet, build_model
from ml.training.self_play import play_game
from ml.training.replay_buffer import ReplayBuffer
from ml.utils.board_encoder import fen_to_tensor, batch_fens_to_tensor


class Trainer:
    def __init__(
        self,
        checkpoint_dir: str = "checkpoints",
        log_dir: str = "runs",
        # Model
        num_filters: int = 128,
        num_res_blocks: int = 10,
        # Self-play
        games_per_iteration: int = 25,
        num_simulations: int = 400,
        # Buffer
        buffer_capacity: int = 500_000,
        # Training
        batch_size: int = 512,
        batches_per_iteration: int = 100,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        # Loss weights
        policy_weight: float = 1.0,
        value_weight: float = 1.0,
        entropy_bonus: float = 0.01,
        # Misc
        device: str = "auto",
        seed: int = 42,
    ):
        torch.manual_seed(seed)
        self.checkpoint_dir      = checkpoint_dir
        self.games_per_iteration = games_per_iteration
        self.num_simulations     = num_simulations
        self.batch_size          = batch_size
        self.batches_per_iter    = batches_per_iteration
        self.policy_weight       = policy_weight
        self.value_weight        = value_weight
        self.entropy_bonus       = entropy_bonus

        os.makedirs(checkpoint_dir, exist_ok=True)

        # Device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else
                                       "mps"  if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        print(f"[Trainer] Using device: {self.device}")

        # Model
        self.model = build_model(num_filters, num_res_blocks).to(self.device)
        print(f"[Trainer] Model parameters: {self.model.num_parameters:,}")

        # Optimizer + scheduler
        self.optimizer = optim.Adam(
            self.model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=1000, eta_min=1e-5
        )

        # Replay buffer
        self.buffer = ReplayBuffer(capacity=buffer_capacity)

        # Logging
        self.writer   = SummaryWriter(log_dir=log_dir)
        self.iteration = 0
        self.total_games = 0

    # ------------------------------------------------------------------
    # Self-play phase
    # ------------------------------------------------------------------

    def _run_self_play(self) -> None:
        """Generate self-play games and push to buffer."""
        self.model.eval()
        t0 = time.time()
        positions = 0

        for g in range(self.games_per_iteration):
            game_data = play_game(
                self.model,
                self.device,
                num_simulations=self.num_simulations,
            )
            self.buffer.push_game(game_data)
            positions += len(game_data)
            self.total_games += 1

        elapsed = time.time() - t0
        print(f"  Self-play: {self.games_per_iteration} games, "
              f"{positions} positions in {elapsed:.1f}s "
              f"({positions/elapsed:.0f} pos/s)")
        self.writer.add_scalar("SelfPlay/positions_per_second", positions / elapsed, self.iteration)
        self.writer.add_scalar("SelfPlay/total_games", self.total_games, self.iteration)

    # ------------------------------------------------------------------
    # Training phase
    # ------------------------------------------------------------------

    def _train_step(self) -> tuple[float, float, float]:
        """One training step. Returns (policy_loss, value_loss, total_loss)."""
        self.model.train()
        fens, policy_targets, value_targets = self.buffer.sample(self.batch_size)

        # Encode board tensors
        board_tensors  = batch_fens_to_tensor(fens).to(self.device)
        policy_targets = policy_targets.to(self.device)
        value_targets  = value_targets.to(self.device)

        # Forward pass
        policy_logits, value_preds = self.model(board_tensors)

        # Policy loss: cross-entropy between MCTS distribution and network output
        log_probs    = F.log_softmax(policy_logits, dim=-1)
        policy_loss  = -(policy_targets * log_probs).sum(dim=-1).mean()

        # Value loss: MSE
        value_loss = F.mse_loss(value_preds, value_targets)

        # Entropy bonus (encourages exploration)
        probs   = F.softmax(policy_logits, dim=-1).clamp(min=1e-8)
        entropy = -(probs * probs.log()).sum(dim=-1).mean()

        total_loss = (
            self.policy_weight  * policy_loss
            + self.value_weight * value_loss
            - self.entropy_bonus * entropy
        )

        self.optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        self.optimizer.step()

        return policy_loss.item(), value_loss.item(), total_loss.item()

    def _run_training(self) -> None:
        """Run a full training phase."""
        if not self.buffer.is_ready:
            print("  Training: buffer not ready, skipping")
            return

        policy_losses, value_losses, total_losses = [], [], []
        for _ in range(self.batches_per_iter):
            pl, vl, tl = self._train_step()
            policy_losses.append(pl)
            value_losses.append(vl)
            total_losses.append(tl)

        self.scheduler.step()

        avg_p = sum(policy_losses) / len(policy_losses)
        avg_v = sum(value_losses) / len(value_losses)
        avg_t = sum(total_losses) / len(total_losses)

        print(f"  Training: policy={avg_p:.4f}  value={avg_v:.4f}  total={avg_t:.4f}")
        self.writer.add_scalar("Loss/policy", avg_p, self.iteration)
        self.writer.add_scalar("Loss/value",  avg_v, self.iteration)
        self.writer.add_scalar("Loss/total",  avg_t, self.iteration)
        self.writer.add_scalar("LR", self.optimizer.param_groups[0]["lr"], self.iteration)

    # ------------------------------------------------------------------
    # Checkpoint
    # ------------------------------------------------------------------

    def save_checkpoint(self, tag: str = "") -> str:
        name = f"sophia_rl_iter{self.iteration:04d}{('_'+tag) if tag else ''}.pt"
        path = os.path.join(self.checkpoint_dir, name)
        torch.save({
            "iteration":   self.iteration,
            "total_games": self.total_games,
            "model":       self.model.state_dict(),
            "optimizer":   self.optimizer.state_dict(),
            "scheduler":   self.scheduler.state_dict(),
        }, path)
        print(f"  Checkpoint saved → {path}")
        return path

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.iteration   = ckpt.get("iteration", 0)
        self.total_games = ckpt.get("total_games", 0)
        print(f"  Loaded checkpoint: iteration {self.iteration}, games {self.total_games}")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, num_iterations: int = 100) -> None:
        """Run the full RL loop for `num_iterations` iterations."""
        print(f"\n{'='*60}")
        print(f" Sophia RL Training — {num_iterations} iterations")
        print(f" Device: {self.device}  |  Buffer capacity: {self.buffer.capacity:,}")
        print(f"{'='*60}\n")

        for i in range(num_iterations):
            self.iteration += 1
            t_start = time.time()
            print(f"\n[Iter {self.iteration:4d}/{num_iterations}]")

            self._run_self_play()
            self._run_training()

            elapsed = time.time() - t_start
            print(f"  Iteration time: {elapsed:.1f}s  |  Buffer size: {len(self.buffer):,}")
            self.writer.add_scalar("Misc/iteration_time_s", elapsed, self.iteration)

            # Save every 10 iterations
            if self.iteration % 10 == 0:
                self.save_checkpoint()

        self.save_checkpoint(tag="final")
        self.writer.close()
        print("\n[Trainer] Training complete.")
