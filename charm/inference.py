from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import load_file
from torch import nn

from . import stack_cache_attention_triton as operators
from ._vqgan import Decoder, VectorQuantizer
from .model import CHARM, ModelConfig


@dataclass(frozen=True)
class Preset:
    resolution: int
    guidance: float
    guidance_power: float
    temperature: float


PRESETS = {
    "charm-h-rec-256": Preset(256, 6.5, 1.2, 1.04),
    "charm-h-rec-512": Preset(512, 16.0, 2.5, 1.0),
}


def _model_config(preset, backend):
    return ModelConfig(token_count=(preset.resolution // 16) ** 2, backend=backend)


def _resolve_backend(backend, device):
    can_use_triton = (
        device.type == "cuda" and torch.version.cuda is not None
        and torch.cuda.is_available() and operators.triton is not None
        and torch.cuda.get_device_capability(device)[0] >= 8
    )
    if backend == "auto":
        return "triton" if can_use_triton else "sdpa"
    if backend == "triton" and not can_use_triton:
        raise RuntimeError("Triton needs a CUDA PyTorch install, Triton, and an NVIDIA GPU with compute capability >= 8. Use --backend sdpa otherwise.")
    if backend not in {"sdpa", "triton"}:
        raise ValueError(f"Unknown backend: {backend}")
    return backend


def _read_weights(filename):
    path = Path(filename)
    if not path.is_file():
        raise FileNotFoundError(f"Weights not found: {path}")
    if path.suffix == ".safetensors":
        weights = load_file(str(path), device="cpu")
    else:
        try:
            weights = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except RuntimeError as exc:
            if "mmap can only be used" not in str(exc):
                raise
            weights = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(weights, dict) or not all(
        isinstance(key, str) and torch.is_tensor(value) for key, value in weights.items()
    ):
        raise ValueError(f"Expected a flat model state dict in {path}, not a training checkpoint.")
    return weights


def _load_generator_weights(preset, weights, backend):
    state = _read_weights(weights)
    # Early checkpoints gave the first summary level a standalone name.
    old_name = "compressed_l1_block_pos_embed"
    new_name = "compressed_summary_block_pos_embed.0"
    if old_name in state and new_name not in state:
        state[new_name] = state.pop(old_name)
    with torch.device("meta"):
        model = CHARM(_model_config(PRESETS[preset], backend))
    model.load_state_dict(state, strict=True, assign=True)
    return model


def load_generator(preset, weights, device="cuda", dtype=None, backend="auto"):
    """Load a checkpoint into the original CHARM-H generator layout."""
    device = torch.device(device)
    backend = _resolve_backend(backend, device)
    if dtype is None:
        dtype = torch.float32
        if device.type == "cuda":
            with torch.cuda.device(device):
                if torch.cuda.is_bf16_supported():
                    dtype = torch.bfloat16
    model = _load_generator_weights(preset, weights, backend)
    return model.to(device=device, dtype=dtype).requires_grad_(False).eval()


class _MaskGitDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = Decoder(SimpleNamespace(
            channel_mult=[1, 1, 2, 2, 4], num_resolutions=5, dropout=0.0,
            hidden_channels=128, num_channels=3, num_res_blocks=2,
            resolution=256, z_channels=256,
        ))
        self.quantize = VectorQuantizer(1024, 256, 0.25)

    def forward(self, tokens):
        return self.decoder(self.quantize.get_codebook_entry(tokens)).clamp(0, 1)


def load_decoder(weights, device="cuda"):
    """Load only the VQ decoder and codebook, with original MaskGIT key names."""
    state = _read_weights(weights)
    model = _MaskGitDecoder()
    decode_state = {name: value for name, value in state.items() if not name.startswith("encoder.")}
    model.load_state_dict(decode_state, strict=True, assign=True)
    return model.to(device=device, dtype=torch.float32).requires_grad_(False).eval()
