"""Load tensor checkpoints without executable pickle objects."""
from collections.abc import Mapping

import torch


def load_state(path):
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(raw, Mapping):
        raise ValueError("Expected a checkpoint mapping")
    for key in ("model_state", "state_dict", "model"):
        if key in raw and isinstance(raw[key], Mapping):
            raw = raw[key]
            break
    if not raw or any(not isinstance(value, torch.Tensor) for value in raw.values()):
        raise ValueError("No tensor state dictionary found")
    return dict(raw)


def load_pretrained_encoder(model, path):
    state = load_state(path)
    for name in ("head.weight", "head.bias"):
        state.pop(name, None)
    model.encoder.load_state_dict(state, strict=True)
