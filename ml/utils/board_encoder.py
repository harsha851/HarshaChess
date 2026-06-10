"""
board_encoder.py
Converts a chess position (FEN string) into a 12×8×8 tensor
suitable for the policy+value neural network.

Plane layout (matches Sophia's typedefs.h PIECES enum order):
  0  PAWN_W    6  PAWN_B
  1  KNIGHT_W  7  KNIGHT_B
  2  BISHOP_W  8  BISHOP_B
  3  ROOK_W    9  ROOK_B
  4  QUEEN_W   10 QUEEN_B
  5  KING_W    11 KING_B

Extra planes (indices 12-18):
  12  Side to move  (all-ones if WHITE, all-zeros if BLACK)
  13  Castling K
  14  Castling Q
  15  Castling k
  16  Castling q
  17  En-passant file (column 0-7 = all-ones on that file, else zero)
  18  Fifty-move counter normalised to [0,1]

Total: 19 × 8 × 8 input
"""

import torch
import numpy as np
import chess  # python-chess for parsing


PIECE_TO_PLANE = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}

NUM_INPUT_PLANES = 19
BOARD_SIZE = 8


def fen_to_tensor(fen: str) -> torch.Tensor:
    """
    Parse a FEN string and return a float32 tensor of shape (19, 8, 8).
    """
    board = chess.Board(fen)
    planes = np.zeros((NUM_INPUT_PLANES, BOARD_SIZE, BOARD_SIZE), dtype=np.float32)

    # Piece planes (0-11)
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is not None:
            plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
            # chess.SQUARES: A1=0 .. H8=63 → row = sq // 8, col = sq % 8
            row, col = sq // 8, sq % 8
            planes[plane, row, col] = 1.0

    # Side to move (plane 12)
    if board.turn == chess.WHITE:
        planes[12, :, :] = 1.0

    # Castling rights (planes 13-16)
    if board.has_kingside_castling_rights(chess.WHITE):
        planes[13, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.WHITE):
        planes[14, :, :] = 1.0
    if board.has_kingside_castling_rights(chess.BLACK):
        planes[15, :, :] = 1.0
    if board.has_queenside_castling_rights(chess.BLACK):
        planes[16, :, :] = 1.0

    # En-passant file (plane 17)
    if board.ep_square is not None:
        ep_col = board.ep_square % 8
        planes[17, :, ep_col] = 1.0

    # Fifty-move counter (plane 18)
    planes[18, :, :] = board.halfmove_clock / 100.0

    return torch.from_numpy(planes)


def batch_fens_to_tensor(fens: list[str]) -> torch.Tensor:
    """Convert a list of FEN strings to a batched tensor (B, 19, 8, 8)."""
    return torch.stack([fen_to_tensor(f) for f in fens])


# --- Move encoding for policy head ---
# We encode moves as an index into a flat 4096-element space:
#   from_square (0-63) × to_square (0-63)
# Promotion moves use the high bits: promo_piece ∈ {Q,R,B,N} adds 4096*piece_offset
# Total policy output: 4672 (4096 normal + 4×(4*7) promotion moves)

NUM_POLICY_OUTPUTS = 4672
_PROMO_OFFSET = 4096
_PROMO_PIECES = [chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT]


def move_to_index(move: chess.Move) -> int:
    """Encode a python-chess Move to a policy index."""
    base = move.from_square * 64 + move.to_square
    if move.promotion is not None:
        promo_idx = _PROMO_PIECES.index(move.promotion)
        return _PROMO_OFFSET + promo_idx * 64 + move.to_square % 8 * 8 + (move.to_square // 8)
    return base


def index_to_move(idx: int, board: chess.Board) -> chess.Move | None:
    """Decode a policy index back to a Move (or None if illegal)."""
    if idx < _PROMO_OFFSET:
        from_sq = idx // 64
        to_sq = idx % 64
        move = chess.Move(from_sq, to_sq)
    else:
        promo_idx = (idx - _PROMO_OFFSET) // 64
        remainder = (idx - _PROMO_OFFSET) % 64
        to_col = remainder // 8
        to_row = remainder % 8
        to_sq = to_row * 8 + to_col
        move = chess.Move(0, to_sq, promotion=_PROMO_PIECES[promo_idx])

    if move in board.legal_moves:
        return move
    return None


def legal_move_mask(fen: str) -> torch.Tensor:
    """Return a boolean mask (NUM_POLICY_OUTPUTS,) True for legal moves."""
    board = chess.Board(fen)
    mask = torch.zeros(NUM_POLICY_OUTPUTS, dtype=torch.bool)
    for move in board.legal_moves:
        mask[move_to_index(move)] = True
    return mask
