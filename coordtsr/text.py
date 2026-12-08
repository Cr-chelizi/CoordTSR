"""Offline BiomedCLIP token extraction with a mask for ordinary tokens."""
import json

import torch
from open_clip.hf_model import HFTextEncoder
from transformers import BertTokenizerFast

from .clip_weights import load_text_tower


class TextEncoder:
    def __init__(self, assets, device="cpu"):
        self.tokenizer = BertTokenizerFast.from_pretrained(str(assets), local_files_only=True)
        config = json.loads((assets / "open_clip_config.json").read_text())["model_cfg"]
        text = config["text_cfg"]
        self.tower = HFTextEncoder(
            str(assets / "text_architecture"),
            output_dim=config["embed_dim"],
            pooler_type=text["hf_pooler_type"],
            proj_type=text["hf_proj_type"],
            pretrained=False,
        )
        raw = torch.load(assets / "open_clip_pytorch_model.bin", map_location="cpu", weights_only=True)
        load_text_tower(self.tower, raw)
        self.tower.eval().requires_grad_(False).to(device)
        self.device = device

    @torch.no_grad()
    def encode(self, texts):
        encoded = self.tokenizer(
            list(texts), padding=True, truncation=False,
            return_special_tokens_mask=True, return_tensors="pt",
        )
        ids = encoded["input_ids"]
        attention = encoded["attention_mask"]
        valid = attention.bool() & ~encoded["special_tokens_mask"].bool()
        if ids.shape[1] > 256:
            raise ValueError("BiomedCLIP inputs exceed 256 tokens, including special tokens")
        rows = []
        for start in range(0, len(ids), 16):
            batch = slice(start, start + 16)
            result = self.tower.transformer(
                input_ids=ids[batch].to(self.device),
                attention_mask=attention[batch].to(self.device),
            )
            rows.append(result.last_hidden_state.cpu())
        tokens = torch.cat(rows)
        if not torch.isfinite(tokens).all():
            raise ValueError("BiomedCLIP returned non-finite token features")
        tokens[~valid] = 0
        return tokens, valid
