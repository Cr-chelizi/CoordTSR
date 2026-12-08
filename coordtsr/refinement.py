"""Masked residual text refinement at a specified decoder scale."""
import torch
from torch import nn
from torch.nn import functional as F


class TokenSpatialRefinement(nn.Module):
    def __init__(self, channels, text_dim=768, width=64, grids=(16, 32)):
        super().__init__()
        if width % 4 or not grids or any(g < 1 for g in grids):
            raise ValueError('Require positive grids and width divisible by four')
        self.grids = tuple(grids)
        self.query = nn.Conv2d(channels, width, 1)
        self.text = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width))
        self.position = nn.Linear(4, width, bias=False)
        self.attention = nn.ModuleList([
            nn.MultiheadAttention(width, 4, dropout=0., batch_first=True)
            for _ in self.grids])
        self.refine = nn.Sequential(
            nn.Conv2d(width + channels, width, 3, padding=1), nn.GELU(),
            nn.Conv2d(width, channels, 1))
        nn.init.zeros_(self.refine[-1].weight)
        nn.init.zeros_(self.refine[-1].bias)

    def forward(self, feature, tokens, valid, pooled=False):
        if tokens.ndim != 3 or valid.shape != tokens.shape[:2]:
            raise ValueError('Require tokens B,L,D and valid B,L')
        if len(feature) != len(tokens) or valid.dtype != torch.bool:
            raise ValueError('Batch mismatch or non-boolean mask')
        if not torch.isfinite(tokens).all():
            raise ValueError('Non-finite text cache')
        # An all-masked MHA row produces NaNs: bypass absent samples entirely.
        present = valid.any(1)
        if not present.any():
            return feature
        v, t, mask = feature[present], tokens[present], valid[present]
        t = self.text(t)
        if pooled:
            mean = (t * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            t = mean[:, None, :].expand_as(t)
        qmap = self.query(v)
        contexts = []
        for grid, attention in zip(self.grids, self.attention):
            h, w = min(grid, v.shape[-2]), min(grid, v.shape[-1])
            yy, xx = torch.meshgrid(
                torch.linspace(-1, 1, h, device=v.device, dtype=v.dtype),
                torch.linspace(-1, 1, w, device=v.device, dtype=v.dtype), indexing='ij')
            pos = torch.stack((xx, yy, xx.square(), yy.square()), -1).reshape(1, h*w, 4)
            q = F.adaptive_avg_pool2d(qmap, (h, w)).flatten(2).transpose(1, 2)
            context, _ = attention(q + self.position(pos), t, t,
                                   key_padding_mask=~mask, need_weights=False)
            context = context.transpose(1, 2).reshape(len(v), -1, h, w)
            contexts.append(F.interpolate(context, v.shape[-2:], mode='bilinear', align_corners=False))
        delta = self.refine(torch.cat((v, torch.stack(contexts).mean(0)), 1))
        result = feature.clone()
        result[present] = v + delta
        return result
