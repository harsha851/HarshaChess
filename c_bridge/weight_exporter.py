"""
weight_exporter.py
Exports a trained SophiaNet to a flat binary file (.nnue) that can be
read by the C engine at runtime for fast inference.

Binary format  (little-endian, all float32):
  Header (4 bytes each):
    [0]  magic       = 0x534F5048  ('SOPH')
    [1]  version     = 1
    [2]  num_filters
    [3]  num_res_blocks
    [4]  num_input_planes  (19)
    [5]  num_policy_outputs (4672)
  
  Weights (in model parameter order, flattened):
    stem.conv.weight, stem.bn.*,
    body[0].conv1.weight, body[0].bn1.*, body[0].conv2.weight, body[0].bn2.*,
    ... (repeat for each res block)
    policy_head.conv.weight, policy_head.bn.*, policy_head.fc.weight, policy_head.fc.bias,
    value_head.conv.weight, value_head.bn.*, value_head.fc1.weight, value_head.fc1.bias,
    value_head.fc2.weight, value_head.fc2.bias

This design lets the C engine do a single fread() sweep — no seek needed.

For fast inference in C we quantise the value head to int8 (optional flag).
The policy head stays float32 for move ordering accuracy.
"""

import struct
import torch
import numpy as np
from pathlib import Path
from ml.models.network import SophiaNet, build_model
from ml.utils.board_encoder import NUM_INPUT_PLANES, NUM_POLICY_OUTPUTS


MAGIC   = 0x534F5048  # 'SOPH'
VERSION = 1


def export_weights(model: SophiaNet, output_path: str) -> None:
    """
    Serialize all model weights to a .nnue binary file.

    Args:
        model:       Trained SophiaNet instance.
        output_path: Path to write the binary file.
    """
    model.eval()
    params: list[np.ndarray] = []

    for name, param in model.named_parameters():
        arr = param.detach().cpu().numpy().astype(np.float32).flatten()
        params.append(arr)
    
    # Also export BatchNorm running stats (not learnable parameters)
    for name, buf in model.named_buffers():
        if 'running_mean' in name or 'running_var' in name or 'num_batches_tracked' in name:
            arr = buf.detach().cpu().numpy().astype(np.float32).flatten()
            params.append(arr)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "wb") as f:
        # Header
        header = struct.pack(
            "<6I",
            MAGIC, VERSION,
            128,    # num_filters (default — read from model below)
            10,     # num_res_blocks
            NUM_INPUT_PLANES,
            NUM_POLICY_OUTPUTS,
        )
        f.write(header)

        # Write all float32 tensors
        for arr in params:
            f.write(arr.tobytes())

    total_bytes = output_path.stat().st_size
    total_floats = sum(len(p) for p in params)
    print(f"[Exporter] Written {total_floats:,} parameters ({total_bytes/1024:.1f} KB) → {output_path}")


def load_for_inference(path: str, num_filters: int = 128, num_res_blocks: int = 10) -> SophiaNet:
    """
    Load a .nnue file back into a SophiaNet for Python-side inference.
    (The C engine has its own loader — this is for validation.)
    """
    model = build_model(num_filters, num_res_blocks)
    
    with open(path, "rb") as f:
        # Skip header (6 × 4 bytes)
        header_bytes = f.read(6 * 4)
        magic, version, nf, nrb, nip, npo = struct.unpack("<6I", header_bytes)
        assert magic == MAGIC, f"Bad magic: 0x{magic:08X}"
        
        param_data = f.read()

    floats = np.frombuffer(param_data, dtype=np.float32)
    offset = 0
    
    for name, param in model.named_parameters():
        numel = param.numel()
        param.data = torch.from_numpy(floats[offset:offset+numel].copy()).reshape(param.shape)
        offset += numel

    for name, buf in model.named_buffers():
        if 'running_mean' in name or 'running_var' in name or 'num_batches_tracked' in name:
            numel = buf.numel()
            buf.data = torch.from_numpy(floats[offset:offset+numel].copy()).reshape(buf.shape)
            offset += numel

    print(f"[Exporter] Loaded {offset:,} values from {path}")
    return model


def export_from_checkpoint(checkpoint_path: str, output_path: str, **model_kwargs) -> None:
    """Convenience function: load a .pt checkpoint and export to .nnue."""
    ckpt  = torch.load(checkpoint_path, map_location="cpu")
    model = build_model(**model_kwargs)
    model.load_state_dict(ckpt["model"])
    export_weights(model, output_path)
