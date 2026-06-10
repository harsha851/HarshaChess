"""
elo_tracker.py
Pits two model checkpoints against each other to estimate ELO delta.

Each "match" is a set of games where both sides play from the same
starting position (colour-swapped). This removes first-move advantage bias.

ELO calculation uses the standard Elo formula:
    expected = 1 / (1 + 10 ^ ((rating_B - rating_A) / 400))
    new_rating = old_rating + K * (score - expected)

Usage:
    tracker = EloTracker(base_model, device)
    delta, wins, draws, losses = tracker.benchmark(new_model, num_games=50)
"""

import chess
import random
import torch
import torch.nn.functional as F
from ml.models.network import SophiaNet, build_model
from ml.utils.board_encoder import fen_to_tensor, legal_move_mask, move_to_index, index_to_move, NUM_POLICY_OUTPUTS


OPENING_POSITIONS = [
    # Standard Sicilian Defence
    "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
    # Queen's Gambit
    "rnbqkbnr/ppp1pppp/8/3p4/2PP4/8/PP2PPPP/RNBQKBNR b KQkq c3 0 2",
    # King's Indian
    "rnbqkb1r/pppppp1p/5np1/8/3PP3/8/PPP2PPP/RNBQKBNR w KQkq - 1 3",
    # French Defence
    "rnbqkbnr/pppp1ppp/4p3/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
    # Starting position
    chess.STARTING_FEN,
]


def _greedy_move(model: SophiaNet, board: chess.Board, device: torch.device) -> chess.Move:
    """Pick the move with the highest policy probability (no MCTS, fast benchmarking)."""
    fen    = board.fen()
    tensor = fen_to_tensor(fen).unsqueeze(0).to(device)
    mask   = legal_move_mask(fen).to(device)

    model.eval()
    with torch.no_grad():
        logits, _ = model(tensor)
        logits = logits.squeeze(0)
        logits[~mask] = float('-inf')
        probs = F.softmax(logits, dim=-1)
        best_idx = probs.argmax().item()

    move = index_to_move(best_idx, board)
    if move is None:
        move = random.choice(list(board.legal_moves))
    return move


def _play_match(
    white_model: SophiaNet,
    black_model: SophiaNet,
    device: torch.device,
    start_fen: str = chess.STARTING_FEN,
    max_moves: int = 200,
) -> float:
    """
    Play one game. White = white_model, Black = black_model.
    Returns: 1.0 (white wins), 0.0 (black wins), 0.5 (draw)
    """
    board = chess.Board(start_fen)
    for _ in range(max_moves):
        if board.is_game_over():
            break
        if board.turn == chess.WHITE:
            move = _greedy_move(white_model, board, device)
        else:
            move = _greedy_move(black_model, board, device)
        board.push(move)

    result = board.result()
    if result == "1-0":   return 1.0
    elif result == "0-1": return 0.0
    return 0.5


class EloTracker:
    def __init__(self, base_model: SophiaNet, device: torch.device, base_elo: int = 1500):
        self.base_model = base_model
        self.device     = device
        self.current_elo = base_elo

    def benchmark(
        self,
        new_model: SophiaNet,
        num_games: int = 50,
        k_factor: float = 32.0,
    ) -> tuple[float, int, int, int]:
        """
        Pit new_model against base_model.

        Returns:
            elo_delta: float  — estimated ELO change for new_model
            wins:  int
            draws: int
            losses: int
        """
        wins = draws = losses = 0
        total_score = 0.0

        positions = (OPENING_POSITIONS * ((num_games // len(OPENING_POSITIONS)) + 1))[:num_games]

        for i, start_fen in enumerate(positions[:num_games]):
            # Alternate colours
            if i % 2 == 0:
                score = _play_match(new_model, self.base_model, self.device, start_fen)
                # score is from white (new_model) perspective
            else:
                score = 1.0 - _play_match(self.base_model, new_model, self.device, start_fen)
                # invert so score is from new_model perspective

            if score == 1.0:  wins += 1
            elif score == 0.5: draws += 1
            else: losses += 1
            total_score += score

        game_score  = total_score / num_games       # fraction of points scored
        expected    = 1.0 / (1.0 + 10 ** ((self.current_elo - self.current_elo) / 400))
        elo_delta   = k_factor * (game_score - 0.5)  # vs same-rated opponent

        win_rate = total_score / num_games
        print(
            f"[ELO] {num_games} games — "
            f"W:{wins} D:{draws} L:{losses} "
            f"({win_rate:.1%} score) — "
            f"Δelo ≈ {elo_delta:+.1f}"
        )
        return elo_delta, wins, draws, losses
