"""
self_play.py
Generates training games by having Sophia play against itself.

Two modes:
  1. PURE NETWORK MCTS  — python-chess + SophiaNet guide Monte Carlo Tree Search.
     Produces high-quality (fen, policy, value) triples. Slower.
  2. ENGINE GUIDED      — Sophia C binary searches N plies; network records positions.
     Faster, leverages existing alpha-beta strength.

This file implements mode-1 (MCTS with the network) which is the proper RL approach.
The SophiaProcess class (mode-2) is a thin wrapper around the compiled C binary.

MCTS parameters:
  num_simulations  — rollouts per move (default 400)
  c_puct           — exploration constant (default 1.4, AlphaZero uses 1.25)
  temperature      — sampling temperature for move selection (anneals to 0 after move 30)
  dirichlet_alpha  — noise on root node (default 0.3 for chess)
  dirichlet_eps    — fraction of noise mixed in (default 0.25)
"""

import math
import random
import torch
import chess
from dataclasses import dataclass, field
from ml.utils.board_encoder import fen_to_tensor, legal_move_mask, move_to_index, index_to_move, NUM_POLICY_OUTPUTS
from ml.models.network import SophiaNet


# ---------- MCTS Node ----------

@dataclass
class MCTSNode:
    fen:   str
    prior: float = 0.0
    parent: "MCTSNode | None" = None

    visit_count:   int   = 0
    value_sum:     float = 0.0
    children:      dict  = field(default_factory=dict)  # move_idx -> MCTSNode
    is_expanded:   bool  = False

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def ucb_score(self, parent_visits: int, c_puct: float) -> float:
        """PUCT formula (AlphaZero variant)."""
        q = self.value
        u = c_puct * self.prior * math.sqrt(parent_visits) / (1 + self.visit_count)
        return q + u


# ---------- MCTS ----------

class MCTS:
    def __init__(
        self,
        model: SophiaNet,
        device: torch.device,
        num_simulations: int = 400,
        c_puct: float = 1.4,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
    ):
        self.model = model
        self.device = device
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps

    def _expand(self, node: MCTSNode) -> float:
        """Run network on this node, expand children, return value estimate."""
        board = chess.Board(node.fen)

        # Terminal check
        if board.is_game_over():
            result = board.result()
            if result == "1/2-1/2":
                return 0.0
            # Whoever just moved won
            return -1.0  # current side is in checkmate

        tensor = fen_to_tensor(node.fen).unsqueeze(0).to(self.device)
        mask   = legal_move_mask(node.fen).to(self.device)

        self.model.eval()
        with torch.no_grad():
            logits, value = self.model(tensor)
            logits = logits.squeeze(0)
            masked = logits.clone()
            masked[~mask] = float('-inf')
            priors = torch.softmax(masked, dim=-1).cpu()

        for move in board.legal_moves:
            idx = move_to_index(move)
            board.push(move)
            child_fen = board.fen()
            board.pop()
            node.children[idx] = MCTSNode(fen=child_fen, prior=priors[idx].item(), parent=node)

        node.is_expanded = True
        return value.item()

    def _select(self, node: MCTSNode) -> list[MCTSNode]:
        """Traverse tree from root to an unexpanded node, return path."""
        path = [node]
        while node.is_expanded and node.children:
            best_idx = max(
                node.children,
                key=lambda idx: node.children[idx].ucb_score(node.visit_count, self.c_puct)
            )
            node = node.children[best_idx]
            path.append(node)
        return path

    def _backprop(self, path: list[MCTSNode], value: float) -> None:
        """Propagate value up the tree, flipping sign at each level."""
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += value
            value = -value

    def _add_dirichlet_noise(self, root: MCTSNode) -> None:
        """Add Dirichlet noise to root priors for exploration."""
        if not root.children:
            return
        noise = torch.distributions.Dirichlet(
            torch.full((len(root.children),), self.dirichlet_alpha)
        ).sample()
        for i, idx in enumerate(root.children):
            child = root.children[idx]
            child.prior = (1 - self.dirichlet_eps) * child.prior + self.dirichlet_eps * noise[i].item()

    def run(self, fen: str) -> tuple[dict[int, int], float]:
        """
        Run MCTS from a position.
        Returns:
            visit_counts: dict mapping move_idx -> visit count
            value:        root value estimate
        """
        root = MCTSNode(fen=fen)
        root_value = self._expand(root)
        self._add_dirichlet_noise(root)

        for _ in range(self.num_simulations - 1):
            path = self._select(root)
            leaf = path[-1]
            value = self._expand(leaf) if not leaf.is_expanded else leaf.value
            self._backprop(path, value)

        visit_counts = {idx: child.visit_count for idx, child in root.children.items()}
        return visit_counts, root_value


# ---------- Self-play game ----------

def play_game(
    model: SophiaNet,
    device: torch.device,
    num_simulations: int = 400,
    max_moves: int = 512,
    temperature_threshold: int = 30,
) -> list[tuple[str, torch.Tensor, float]]:
    """
    Play one full self-play game.
    Returns a list of (fen, policy_target, value_target) triples.
    """
    mcts   = MCTS(model, device, num_simulations=num_simulations)
    board  = chess.Board()
    history: list[tuple[str, torch.Tensor]] = []  # (fen, policy_target) before outcome

    move_count = 0
    while not board.is_game_over() and move_count < max_moves:
        fen = board.fen()
        visit_counts, _ = mcts.run(fen)

        # Build policy target vector from visit counts
        policy_target = torch.zeros(NUM_POLICY_OUTPUTS, dtype=torch.float32)
        total_visits = sum(visit_counts.values())
        for idx, count in visit_counts.items():
            policy_target[idx] = count / total_visits

        # Sample move: use temperature in opening, greedy after threshold
        temperature = 1.0 if move_count < temperature_threshold else 0.0
        if temperature > 0:
            counts = torch.tensor([visit_counts.get(i, 0) for i in range(NUM_POLICY_OUTPUTS)], dtype=torch.float)
            move_probs = counts ** (1.0 / temperature)
            move_probs /= move_probs.sum()
            chosen_idx = torch.multinomial(move_probs, 1).item()
        else:
            chosen_idx = max(visit_counts, key=visit_counts.get)

        move = index_to_move(chosen_idx, board)
        if move is None or move not in board.legal_moves:
            # Fallback: pick any legal move
            move = random.choice(list(board.legal_moves))

        history.append((fen, policy_target))
        board.push(move)
        move_count += 1

    # Determine outcome
    result_str = board.result()
    if result_str == "1-0":
        outcome = 1.0   # white wins
    elif result_str == "0-1":
        outcome = -1.0  # black wins
    else:
        outcome = 0.0   # draw or adjudicated

    # Assign value targets from each side's perspective
    # Flip sign for black positions (they played from opponent's perspective)
    training_data = []
    for i, (fen, policy_target) in enumerate(history):
        # i=0 is white's first move (white to move)
        # Even plies = white to move, odd = black to move
        is_white_to_move = (i % 2 == 0)
        value_target = outcome if is_white_to_move else -outcome
        training_data.append((fen, policy_target, value_target))

    return training_data


# ---------- Parallel self-play worker ----------

def self_play_worker(args):
    """Multiprocessing-compatible wrapper around play_game."""
    model_state_dict, device_str, num_simulations, game_idx = args
    from ml.models.network import build_model
    device = torch.device(device_str)
    model  = build_model().to(device)
    model.load_state_dict(model_state_dict)
    game_data = play_game(model, device, num_simulations=num_simulations)
    return game_idx, game_data
