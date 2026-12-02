"""Self-contained pure-PyTorch UniVLA Stage-2 LAM (DINOv2-ViT-B/14-reg + Controllable ST-Transformer + VQ).

Reference architecture: UniVLA (RSS 2025) `ControllableDINOLatentActionModel`,
matching the exact `state_dict` keys of official `lam-stage-2.ckpt` without
requiring `torch.hub` internet downloads, `einops`, `rotary_embedding_torch`,
or `lightning`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# =============================================================================
# Pure-PyTorch DINOv2 ViT-B/14 with register tokens (facebookresearch/dinov2)
# =============================================================================

class _DinoPatchEmbed(nn.Module):
    def __init__(self, img_size: int = 518, patch_size: int = 14, in_chans: int = 3, embed_dim: int = 768):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                        # (B, D, H/P, W/P)
        return x.flatten(2).transpose(1, 2)     # (B, N, D)


class _DinoLayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class _DinoAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).contiguous().reshape(b, n, c)
        return self.proj(out)


class _DinoMLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: float = 4.0):
        super().__init__()
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden, bias=True)
        self.fc2 = nn.Linear(hidden, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _DinoBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 12, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = _DinoAttention(dim, num_heads=num_heads)
        self.ls1 = _DinoLayerScale(dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = _DinoMLP(dim, mlp_ratio=mlp_ratio)
        self.ls2 = _DinoLayerScale(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.ls1(self.attn(self.norm1(x)))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class _DinoVisionTransformer(nn.Module):
    """Exact state_dict-compatible DINOv2 ViT-B/14-reg encoder."""

    def __init__(
        self,
        *,
        embed_dim: int = 768,
        depth: int = 12,
        num_heads: int = 12,
        patch_size: int = 14,
        num_register_tokens: int = 4,
        pos_embed_len: int = 1370,
        mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_register_tokens = num_register_tokens

        self.patch_embed = _DinoPatchEmbed(patch_size=patch_size, embed_dim=embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, pos_embed_len, embed_dim))
        self.mask_token = nn.Parameter(torch.zeros(1, embed_dim))
        if num_register_tokens > 0:
            self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, embed_dim))
        else:
            self.register_tokens = None

        self.blocks = nn.ModuleList([
            _DinoBlock(embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)

    def _interpolate_pos_encoding(self, x: torch.Tensor, w: int, h: int) -> torch.Tensor:
        npatch = x.shape[1] - 1
        n = self.pos_embed.shape[1] - 1
        if npatch == n and w == h:
            return self.pos_embed
        class_pos_embed = self.pos_embed[:, :1]
        patch_pos_embed = self.pos_embed[:, 1:]
        dim = x.shape[-1]
        h0 = h // self.patch_size
        w0 = w // self.patch_size
        m = int(round(math.sqrt(n)))
        # Official dinov2_vitb14_reg uses interpolate_antialias=True, interpolate_offset=0.0
        patch_pos_embed = patch_pos_embed.reshape(1, m, m, dim).permute(0, 3, 1, 2).float()
        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            size=(h0, w0),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(1, -1, dim).to(x.dtype)
        return torch.cat((class_pos_embed, patch_pos_embed), dim=1)

    def forward_patchtokens(self, x: torch.Tensor) -> torch.Tensor:
        """Return `x_norm_patchtokens` of shape (B, (H/P)*(W/P), embed_dim)."""
        b, _, h, w = x.shape
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(b, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self._interpolate_pos_encoding(x, w, h)
        if self.register_tokens is not None:
            x = torch.cat((x[:, :1], self.register_tokens.expand(b, -1, -1), x[:, 1:]), dim=1)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x[:, 1 + self.num_register_tokens :]


# =============================================================================
# UniVLA Spatio-Temporal Transformer + VectorQuantizer (matching genie/modules)
# =============================================================================

class _PositionalEncoding(nn.Module):
    def __init__(self, model_dim: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, model_dim)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        exponent = torch.arange(0, model_dim, 2, dtype=torch.float32) * -(math.log(10000.0) / model_dim)
        div_term = torch.exp(exponent)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pos_enc", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pos_enc[: x.shape[2]].to(device=x.device, dtype=x.dtype)


class _SelfAttention(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        inner_dim = model_dim // num_heads
        self.scale = inner_dim ** -0.5
        self.heads = num_heads
        self.to_q = nn.Linear(model_dim, model_dim, bias=False)
        self.to_k = nn.Linear(model_dim, model_dim, bias=False)
        self.to_v = nn.Linear(model_dim, model_dim, bias=False)
        self.to_out = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        b, n, c = x.shape
        d = c // self.heads
        q = self.to_q(x).reshape(b, n, self.heads, d).transpose(1, 2)
        k = self.to_k(x).reshape(b, n, self.heads, d).transpose(1, 2)
        v = self.to_v(x).reshape(b, n, self.heads, d).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().reshape(b, n, c)
        return self.to_out(out)


class _SpatioTemporalBlock(nn.Module):
    def __init__(self, model_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.spatial_attn = _SelfAttention(model_dim, num_heads, dropout=dropout)
        self.temporal_attn = _SelfAttention(model_dim, num_heads, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(model_dim, model_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim * 4, model_dim),
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.norm3 = nn.LayerNorm(model_dim)

    def forward(self, x: torch.Tensor, causal_temporal: bool = True) -> torch.Tensor:
        b, t_len, s_len, e = x.shape

        # Spatial attention
        xs = x.reshape(b * t_len, s_len, e)
        xs = xs + self.spatial_attn(self.norm1(xs), is_causal=False)
        x = xs.reshape(b, t_len, s_len, e)

        # Temporal attention
        xt = x.permute(0, 2, 1, 3).contiguous().reshape(b * s_len, t_len, e)
        xt = xt + self.temporal_attn(self.norm2(xt), is_causal=causal_temporal)
        x = xt.reshape(b, s_len, t_len, e).permute(0, 2, 1, 3).contiguous()

        # Feedforward
        x = x + self.ffn(self.norm3(x))
        return x


class _SpatioTemporalTransformer(nn.Module):
    def __init__(
        self,
        *,
        in_dim: int,
        model_dim: int,
        num_blocks: int,
        num_heads: int,
        dropout: float = 0.0,
        causal_temporal: bool = True,
    ):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, model_dim),
            nn.LayerNorm(model_dim),
        )
        self.pos_enc = _PositionalEncoding(model_dim)
        self.transformer_blocks = nn.ModuleList([
            _SpatioTemporalBlock(model_dim, num_heads, dropout=dropout)
            for _ in range(num_blocks)
        ])
        self.out = nn.Identity()
        self.causal_temporal = causal_temporal

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ffn(x)
        x = self.pos_enc(x)
        for block in self.transformer_blocks:
            x = block(x, causal_temporal=self.causal_temporal)
        return self.out(x)


class _VectorQuantizer(nn.Module):
    def __init__(self, num_latents: int, latent_dim: int):
        super().__init__()
        self.codebook = nn.Embedding(num_latents, latent_dim)
        self.num_latents = num_latents

    def quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize x (B, L, D) -> (z_q (B, L, D), indices (B, L))."""
        distance = torch.cdist(x, self.codebook.weight)
        indices = torch.argmin(distance, dim=-1)
        z_q = self.codebook(indices)
        return z_q, indices


def _normalize_univla_state_dict(raw: Any) -> dict[str, torch.Tensor]:
    if isinstance(raw, dict) and "state_dict" in raw and isinstance(raw["state_dict"], dict):
        raw = raw["state_dict"]
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected UniVLA checkpoint object type: {type(raw)}")

    cleaned: dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        key = k
        if key.startswith("module."):
            key = key[len("module.") :]
        if key.startswith("lam."):
            key = key[len("lam.") :]
        # Flatten chunked DINOv2 block keys (blocks.<chunk>.<idx>.* -> blocks.<idx>.*) if present
        if key.startswith("dino_encoder.blocks."):
            parts = key.split(".")
            if len(parts) >= 5 and parts[2].isdigit() and parts[3].isdigit():
                key = ".".join([parts[0], parts[1], parts[3], *parts[4:]])
        cleaned[key] = v
    return cleaned


def load_univla_state_dict(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"UniVLA LAM checkpoint not found: {path}")
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    return _normalize_univla_state_dict(raw)


def infer_univla_stage2_config(state_dict: dict[str, torch.Tensor]) -> dict[str, int]:
    """Infer all Stage-2 ControllableDINOLatentActionModel hyperparameters from state_dict."""
    required = ("action_latent_controllable", "action_latent", "vq_action.codebook.weight", "vq.codebook.weight")
    missing = [k for k in required if k not in state_dict]
    if missing:
        raise KeyError(
            f"Checkpoint does not look like a UniVLA Stage-2 LAM (missing {missing}). "
            "Make sure you are passing lam-stage-2.ckpt."
        )

    num_codes = int(state_dict["action_latent_controllable"].shape[2])
    dino_dim = int(state_dict["action_latent_controllable"].shape[3])
    model_dim = int(state_dict["encoder.ffn.1.weight"].shape[0])
    num_latents, latent_dim = state_dict["vq_action.codebook.weight"].shape
    num_latents_uncontrol = int(state_dict["vq.codebook.weight"].shape[0])

    enc_block_ids = {
        int(k.split(".")[2]) for k in state_dict if k.startswith("encoder.transformer_blocks.")
    }
    enc_blocks = max(enc_block_ids) + 1
    num_heads = max(1, model_dim // 64)

    dino_patch_size = 14
    dino_depth = 12
    dino_num_heads = max(1, dino_dim // 64)
    dino_num_registers = 4
    dino_pos_embed_len = 1370
    dino_mlp_ratio = 4.0

    if "dino_encoder.patch_embed.proj.weight" in state_dict:
        dino_patch_size = int(state_dict["dino_encoder.patch_embed.proj.weight"].shape[2])
        dino_block_ids = {
            int(k.split(".")[2]) for k in state_dict if k.startswith("dino_encoder.blocks.")
        }
        dino_depth = max(dino_block_ids) + 1
        dino_pos_embed_len = int(state_dict["dino_encoder.pos_embed"].shape[1])
        dino_num_registers = (
            int(state_dict["dino_encoder.register_tokens"].shape[1])
            if "dino_encoder.register_tokens" in state_dict else 0
        )
        if "dino_encoder.blocks.0.mlp.fc1.weight" in state_dict:
            dino_mlp_ratio = float(state_dict["dino_encoder.blocks.0.mlp.fc1.weight"].shape[0] / dino_dim)

    return {
        "dino_dim": int(dino_dim),
        "model_dim": int(model_dim),
        "latent_dim": int(latent_dim),
        "num_latents": int(num_latents),
        "num_latents_uncontrol": int(num_latents_uncontrol),
        "num_codes": int(num_codes),
        "enc_blocks": int(enc_blocks),
        "num_heads": int(num_heads),
        "dino_patch_size": int(dino_patch_size),
        "dino_depth": int(dino_depth),
        "dino_num_heads": int(dino_num_heads),
        "dino_num_registers": int(dino_num_registers),
        "dino_pos_embed_len": int(dino_pos_embed_len),
        "dino_mlp_ratio": dino_mlp_ratio,
    }


class UniVLAStage2Encoder(nn.Module):
    """Encoder + Dual-VQ portion of UniVLA `ControllableDINOLatentActionModel`."""

    def __init__(
        self,
        *,
        dino_dim: int = 768,
        model_dim: int = 768,
        latent_dim: int = 128,
        num_latents: int = 16,
        num_latents_uncontrol: int = 16,
        num_codes: int = 4,
        enc_blocks: int = 12,
        num_heads: int = 12,
        dino_patch_size: int = 14,
        dino_depth: int = 12,
        dino_num_heads: int = 12,
        dino_num_registers: int = 4,
        dino_pos_embed_len: int = 1370,
        dino_mlp_ratio: float = 4.0,
    ):
        super().__init__()
        self.num_codes = num_codes
        self.latent_dim = latent_dim
        self.dino_patch_size = dino_patch_size

        self.register_buffer("imagenet_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("imagenet_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

        self.dino_encoder = _DinoVisionTransformer(
            embed_dim=dino_dim,
            depth=dino_depth,
            num_heads=dino_num_heads,
            patch_size=dino_patch_size,
            num_register_tokens=dino_num_registers,
            pos_embed_len=dino_pos_embed_len,
            mlp_ratio=dino_mlp_ratio,
        )
        self.action_latent = nn.Parameter(torch.empty(1, 1, num_codes, dino_dim))
        self.action_latent_controllable = nn.Parameter(torch.empty(1, 1, num_codes, dino_dim))
        self.encoder = _SpatioTemporalTransformer(
            in_dim=dino_dim,
            model_dim=model_dim,
            num_blocks=enc_blocks,
            num_heads=num_heads,
            dropout=0.0,
            causal_temporal=True,
        )
        self.to_codebook = nn.Linear(model_dim, latent_dim)
        self.to_codebook_uncontrol = nn.Linear(model_dim, latent_dim)
        self.vq = _VectorQuantizer(num_latents=num_latents_uncontrol, latent_dim=latent_dim)
        self.vq_action = _VectorQuantizer(num_latents=num_latents, latent_dim=latent_dim)

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        device: str | torch.device = "cuda",
    ) -> tuple["UniVLAStage2Encoder", dict[str, Any]]:
        sd = load_univla_state_dict(checkpoint_path)
        cfg = infer_univla_stage2_config(sd)
        model = cls(**cfg)
        missing, _ = model.load_state_dict(sd, strict=False)
        # All encoder, DINOv2, and VQ keys must be present (decoder keys are intentionally ignored).
        if missing:
            raise RuntimeError(
                f"Missing required UniVLA Stage-2 encoder/DINOv2/VQ weights in {checkpoint_path}: {missing[:10]}"
            )
        model.eval().to(device)
        return model, cfg

    @torch.no_grad()
    def encode_video_pair(self, videos: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode paired video tensor (B, 2, 3, H, W) in [0, 1] into task-centric latent actions."""
        b, t, c, h, w = videos.shape
        if t != 2:
            raise ValueError(f"Expected 2 frames (start, end), got T={t}")
        if h % self.dino_patch_size != 0 or w % self.dino_patch_size != 0:
            raise ValueError(f"Image size ({h}, {w}) must be divisible by patch_size={self.dino_patch_size}")

        flat = videos.reshape(b * t, c, h, w)
        flat = (flat - self.imagenet_mean) / self.imagenet_std
        dino_features = self.dino_encoder.forward_patchtokens(flat)     # (B*2, N_p, 768)
        dino_features = dino_features.reshape(b, t, -1, dino_features.shape[-1])

        action_pad = self.action_latent.expand(b, t, -1, -1)
        action_pad_ctrl = self.action_latent_controllable.expand(b, t, -1, -1)
        padded = torch.cat([action_pad_ctrl, action_pad, dino_features], dim=2)

        z = self.encoder(padded)                                        # (B, 2, 8+N_p, D)

        # Task-centric controllable branch (Stage-2 primary output)
        z_action = self.to_codebook(z[:, 1, : self.num_codes])          # (B, 4, 128)
        z_q, indices = self.vq_action.quantize(z_action)                # (B, 4, 128), (B, 4)

        # Task-irrelevant uncontrollable branch (frozen Stage-1 codebook)
        z_uncontrol = self.to_codebook_uncontrol(z[:, 1, self.num_codes : self.num_codes * 2])
        z_q_uncontrol, indices_uncontrol = self.vq.quantize(z_uncontrol)

        return {
            "quantized": z_q,                         # (B, 4, 128) task-centric post-VQ
            "pre_quant": z_action,                    # (B, 4, 128) task-centric pre-VQ
            "tokens": indices,                        # (B, 4)
            "uncontrollable": z_q_uncontrol,          # (B, 4, 128) task-irrelevant post-VQ
            "tokens_uncontrol": indices_uncontrol,    # (B, 4)
        }
