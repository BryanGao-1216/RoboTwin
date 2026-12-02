"""Self-contained pure-PyTorch LAPA LAQ encoder + NSVQ compatible with official .pt checkpoints.

Reference architecture: Latent Action Pretraining from Videos (LAPA, ICLR 2025),
matching the exact state_dict keys of official `laq_openx.pt` without requiring
external `laq_model`, `einops`, or `beartype` packages.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


def _l2norm(t: torch.Tensor) -> torch.Tensor:
    return F.normalize(t, dim=-1)


class _BiaslessLayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.layer_norm(x, x.shape[-1:], self.gamma, self.beta)


class _GEGLU(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = x.chunk(2, dim=-1)
        return F.gelu(gate) * x


def _feed_forward(dim: int, mult: int = 4, dropout: float = 0.0) -> nn.Sequential:
    inner_dim = int(mult * (2 / 3) * dim)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim * 2, bias=False),
        _GEGLU(),
        nn.Dropout(dropout),
        nn.Linear(inner_dim, dim, bias=False),
    )


class _PatchRearrange(nn.Module):
    """Equivalent to einops Rearrange('b c 1 (h p1) (w p2) -> b 1 h w (c p1 p2)')."""

    def __init__(self, patch_h: int, patch_w: int):
        super().__init__()
        self.p1 = patch_h
        self.p2 = patch_w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, t, H, W = x.shape
        h = H // self.p1
        w = W // self.p2
        x = x.reshape(b, c, t, h, self.p1, w, self.p2)
        x = x.permute(0, 2, 3, 5, 1, 4, 6).contiguous()
        return x.reshape(b, t, h, w, c * self.p1 * self.p2)


class _PEG(nn.Module):
    def __init__(self, dim: int, causal: bool = False):
        super().__init__()
        self.causal = causal
        self.dsconv = nn.Conv3d(dim, dim, 3, groups=dim)

    def forward(self, x: torch.Tensor, shape: tuple[int, int, int, int] | None = None) -> torch.Tensor:
        needs_shape = x.ndim == 3
        orig_shape = x.shape
        if needs_shape:
            assert shape is not None
            x = x.reshape(*shape, -1)
        # (b, t, h, w, d) -> (b, d, t, h, w)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        frame_padding = (2, 0) if self.causal else (1, 1)
        x = F.pad(x, (1, 1, 1, 1, *frame_padding), value=0.0)
        x = self.dsconv(x)
        # (b, d, t, h, w) -> (b, t, h, w, d)
        x = x.permute(0, 2, 3, 4, 1).contiguous()
        return x.reshape(orig_shape)


class _Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        dim_head: int = 64,
        heads: int = 8,
        num_null_kv: int = 0,
        dropout: float = 0.0,
        scale: float = 8.0,
    ):
        super().__init__()
        self.heads = heads
        self.scale = scale
        inner_dim = dim_head * heads

        self.attn_dropout = nn.Dropout(dropout)
        self.norm = _BiaslessLayerNorm(dim)
        self.context_norm = _BiaslessLayerNorm(dim)

        self.num_null_kv = num_null_kv
        self.null_kv = nn.Parameter(torch.randn(heads, 2 * num_null_kv, dim_head))

        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.q_scale = nn.Parameter(torch.ones(dim_head))
        self.k_scale = nn.Parameter(torch.ones(dim_head))
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, n, _ = x.shape
        x = self.norm(x)
        q = self.to_q(x)
        k, v = self.to_kv(x).chunk(2, dim=-1)

        d = q.shape[-1] // self.heads
        q = q.reshape(b, n, self.heads, d).permute(0, 2, 1, 3)
        k = k.reshape(b, n, self.heads, d).permute(0, 2, 1, 3)
        v = v.reshape(b, n, self.heads, d).permute(0, 2, 1, 3)

        if self.num_null_kv > 0:
            nk, nv = self.null_kv.reshape(1, self.heads, self.num_null_kv, 2, d).expand(b, -1, -1, -1, -1).unbind(dim=-2)
            k = torch.cat((nk, k), dim=-2)
            v = torch.cat((nv, v), dim=-2)

        q = _l2norm(q) * self.q_scale
        k = _l2norm(k) * self.k_scale

        sim = torch.einsum("bhid,bhjd->bhij", q, k) * self.scale
        if attn_bias is not None:
            if self.num_null_kv > 0:
                attn_bias = F.pad(attn_bias, (self.num_null_kv, 0), value=0.0)
            sim = sim + attn_bias

        attn = self.attn_dropout(sim.softmax(dim=-1))
        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.permute(0, 2, 1, 3).contiguous().reshape(b, n, self.heads * d)
        return self.to_out(out)


class _ContinuousPositionBias(nn.Module):
    def __init__(self, *, dim: int, heads: int, num_dims: int = 2, layers: int = 2, log_dist: bool = True):
        super().__init__()
        self.num_dims = num_dims
        self.log_dist = log_dist
        self.net = nn.ModuleList([])
        self.net.append(nn.Sequential(nn.Linear(num_dims, dim), nn.LeakyReLU(0.1)))
        for _ in range(layers - 1):
            self.net.append(nn.Sequential(nn.Linear(dim, dim), nn.LeakyReLU(0.1)))
        self.net.append(nn.Linear(dim, heads))
        self.register_buffer("rel_pos", None, persistent=False)

    def forward(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        if self.rel_pos is None or self.rel_pos.device != device or self.rel_pos.shape[0] != h * w:
            positions = [torch.arange(d, device=device) for d in (h, w)]
            grid = torch.stack(torch.meshgrid(*positions, indexing="ij"))  # (2, h, w)
            grid = grid.reshape(2, h * w).transpose(0, 1)  # (h*w, 2)
            rel_pos = grid[:, None, :] - grid[None, :, :]  # (h*w, h*w, 2)
            if self.log_dist:
                rel_pos = torch.sign(rel_pos) * torch.log(rel_pos.abs() + 1.0)
            self.register_buffer("rel_pos", rel_pos, persistent=False)

        x = self.rel_pos.float()
        for layer in self.net:
            x = layer(x)
        return x.permute(2, 0, 1).contiguous()


class _Transformer(nn.Module):
    def __init__(self, dim: int, *, depth: int, dim_head: int = 64, heads: int = 8, peg_causal: bool = True):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                _PEG(dim=dim, causal=peg_causal),
                _Attention(dim=dim, dim_head=dim_head, heads=heads, num_null_kv=0),
                None,
                _feed_forward(dim=dim, mult=4),
            ]))
        self.norm_out = _BiaslessLayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        *,
        video_shape: tuple[int, int, int, int],
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        for peg, self_attn, _, ff in self.layers:
            x = peg(x, shape=video_shape) + x
            x = self_attn(x, attn_bias=attn_bias) + x
            x = ff(x) + x
        return self.norm_out(x)


class _NSVQ(nn.Module):
    """Inference-exact NSVQ matching LAPA's laq_model/nsvq.py state_dict keys."""

    def __init__(
        self,
        dim: int,
        num_embeddings: int,
        embedding_dim: int,
        code_seq_len: int = 4,
        patch_size: int = 32,
        image_size: int = 256,
    ):
        super().__init__()
        self.dim = dim
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.code_seq_len = code_seq_len
        self.patch_size = patch_size
        self.image_size = image_size

        self.codebooks = nn.Parameter(torch.randn(num_embeddings, embedding_dim))
        self.project_in = nn.Linear(dim, embedding_dim)
        self.project_out = nn.Linear(embedding_dim, dim)

        if code_seq_len == 1:
            self.cnn_encoder = nn.Sequential(
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=4, stride=1, padding=0),
            )
        elif code_seq_len == 2:
            self.cnn_encoder = nn.Sequential(
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=(3, 4), stride=1, padding=0),
            )
        elif code_seq_len == 4:
            self.cnn_encoder = nn.Sequential(
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, stride=1, padding=0),
            )
        elif code_seq_len == 16:
            self.cnn_encoder = nn.Sequential(
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, stride=2, padding=1),
                nn.ReLU(),
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, stride=2, padding=1),
            )
        elif code_seq_len in (64, 256):
            self.cnn_encoder = nn.Sequential(
                nn.Conv2d(embedding_dim, embedding_dim, kernel_size=3, stride=2, padding=1),
            )
        else:
            raise ValueError(f"Unsupported code_seq_len={code_seq_len}")

    def encode_frame_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        b = tokens.shape[0]
        grid = self.image_size // self.patch_size
        x = self.project_in(tokens)                                   # (B, H*W, D_q)
        x = x.permute(0, 2, 1).contiguous().reshape(b, self.embedding_dim, grid, grid)
        x = self.cnn_encoder(x)                                       # (B, D_q, h', w')
        x = x.reshape(b, self.embedding_dim, -1).permute(0, 2, 1).contiguous()
        return x                                                      # (B, code_seq_len, D_q)

    def quantize_pair(
        self,
        first_tokens: torch.Tensor,
        last_tokens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (pre_quant_z_e, quantized_z_q, token_indices).

        Shapes:
          - z_e: (B, code_seq_len, quant_dim)
          - z_q: (B, code_seq_len, quant_dim)
          - indices: (B, code_seq_len) int64
        """
        b = first_tokens.shape[0]
        z_first = self.encode_frame_tokens(first_tokens)
        z_last = self.encode_frame_tokens(last_tokens)
        z_e = z_last - z_first                                        # (B, L, D_q)
        flat = z_e.reshape(-1, self.embedding_dim)                    # (B*L, D_q)
        cb = self.codebooks
        distances = (
            torch.sum(flat ** 2, dim=1, keepdim=True)
            - 2.0 * torch.matmul(flat, cb.t())
            + torch.sum(cb.t() ** 2, dim=0, keepdim=True)
        )
        min_indices = torch.argmin(distances, dim=1)                  # (B*L,)
        z_q = cb[min_indices].reshape(b, -1, self.embedding_dim)      # (B, L, D_q)
        indices = min_indices.reshape(b, -1)                          # (B, L)
        return z_e, z_q, indices


def infer_laq_config_from_state_dict(
    state_dict: dict[str, torch.Tensor],
    *,
    image_size: int = 256,
) -> dict[str, int]:
    """Infer all LAQ architectural hyperparameters directly from a .pt state_dict."""
    if "vq.codebooks" not in state_dict or "vq.project_in.weight" not in state_dict:
        raise KeyError("Checkpoint does not look like a LAPA LAQ state_dict (missing 'vq.codebooks')")

    codebook_size, quant_dim = state_dict["vq.codebooks"].shape
    _, dim = state_dict["vq.project_in.weight"].shape

    patch_in = state_dict["to_patch_emb_first_frame.2.weight"].shape[1]
    patch_size = int(round(math.sqrt(patch_in / 3.0)))
    if 3 * patch_size * patch_size != patch_in:
        raise ValueError(f"Unexpected patch linear in_features={patch_in}")

    spatial_layers = {
        int(k.split(".")[2]) for k in state_dict if k.startswith("enc_spatial_transformer.layers.")
    }
    temporal_layers = {
        int(k.split(".")[2]) for k in state_dict if k.startswith("enc_temporal_transformer.layers.")
    }
    spatial_depth = max(spatial_layers) + 1
    temporal_depth = max(temporal_layers) + 1

    heads = int(state_dict["spatial_rel_pos_bias.net.2.weight"].shape[0])
    dim_head = int(state_dict["enc_spatial_transformer.layers.0.1.q_scale"].shape[0])

    # Infer code_seq_len from vq.cnn_encoder conv kernel shapes
    if "vq.cnn_encoder.2.weight" in state_dict:
        kh, kw = state_dict["vq.cnn_encoder.2.weight"].shape[2:]
        if (kh, kw) == (4, 4):
            code_seq_len = 1
        elif (kh, kw) == (3, 4):
            code_seq_len = 2
        elif (kh, kw) == (3, 3):
            # Official laq_openx.pt uses 256 / 32 = 8x8 grid -> stride 2 -> 4x4 -> kernel 3 stride 1 -> 2x2 (4 tokens)
            code_seq_len = 4 if (image_size // patch_size) == 8 else 16
        else:
            raise ValueError(f"Unsupported vq.cnn_encoder.2 kernel={(kh, kw)}")
    else:
        grid = image_size // patch_size
        code_seq_len = (grid // 2) ** 2

    return {
        "dim": int(dim),
        "quant_dim": int(quant_dim),
        "codebook_size": int(codebook_size),
        "image_size": int(image_size),
        "patch_size": int(patch_size),
        "spatial_depth": int(spatial_depth),
        "temporal_depth": int(temporal_depth),
        "dim_head": int(dim_head),
        "heads": int(heads),
        "code_seq_len": int(code_seq_len),
    }


def load_laq_state_dict(checkpoint_path: str | Path) -> dict[str, torch.Tensor]:
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"LAPA LAQ checkpoint not found: {path}")
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for container_key in ("model", "state_dict", "laq"):
            if container_key in raw and isinstance(raw[container_key], dict):
                raw = raw[container_key]
                break
    if not isinstance(raw, dict):
        raise ValueError(f"Unexpected checkpoint object type: {type(raw)}")
    return {
        (k.replace("module.", "", 1) if k.startswith("module.") else k): v
        for k, v in raw.items()
        if isinstance(v, torch.Tensor)
    }


class LAPALAQEncoder(nn.Module):
    """Encoder + NSVQ portion of LAPA LatentActionQuantization."""

    def __init__(
        self,
        *,
        dim: int = 1024,
        quant_dim: int = 32,
        codebook_size: int = 8,
        image_size: int = 256,
        patch_size: int = 32,
        spatial_depth: int = 8,
        temporal_depth: int = 8,
        dim_head: int = 64,
        heads: int = 16,
        code_seq_len: int = 4,
        channels: int = 3,
    ):
        super().__init__()
        self.dim = dim
        self.quant_dim = quant_dim
        self.codebook_size = codebook_size
        self.image_size = image_size
        self.patch_size = patch_size
        self.code_seq_len = code_seq_len
        assert image_size % patch_size == 0

        self.spatial_rel_pos_bias = _ContinuousPositionBias(dim=dim, heads=heads)
        self.to_patch_emb_first_frame = nn.Sequential(
            _PatchRearrange(patch_size, patch_size),
            nn.LayerNorm(channels * patch_size * patch_size),
            nn.Linear(channels * patch_size * patch_size, dim),
            nn.LayerNorm(dim),
        )
        self.enc_spatial_transformer = _Transformer(
            dim=dim, depth=spatial_depth, dim_head=dim_head, heads=heads, peg_causal=True,
        )
        self.enc_temporal_transformer = _Transformer(
            dim=dim, depth=temporal_depth, dim_head=dim_head, heads=heads, peg_causal=True,
        )
        self.vq = _NSVQ(
            dim=dim,
            num_embeddings=codebook_size,
            embedding_dim=quant_dim,
            code_seq_len=code_seq_len,
            patch_size=patch_size,
            image_size=image_size,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        *,
        image_size: int = 256,
        device: str | torch.device = "cuda",
    ) -> tuple["LAPALAQEncoder", dict[str, Any]]:
        sd = load_laq_state_dict(checkpoint_path)
        cfg = infer_laq_config_from_state_dict(sd, image_size=image_size)
        model = cls(**cfg)
        missing, _ = model.load_state_dict(sd, strict=False)
        # Every encoder + VQ weight must be present in the checkpoint (decoder keys are ignored).
        if missing:
            raise RuntimeError(
                f"Missing required LAPA encoder/VQ weights in {checkpoint_path}: {missing[:10]}"
            )
        model.eval().to(device)
        return model, cfg

    @torch.no_grad()
    def encode_video_pair(self, video: torch.Tensor) -> dict[str, torch.Tensor]:
        """Encode paired video tensor (B, 3, 2, H, W) in [0, 1] into latent actions."""
        b, _, f, H, W = video.shape
        if f != 2 or H != self.image_size or W != self.image_size:
            raise ValueError(f"Expected video shape (B, 3, 2, {self.image_size}, {self.image_size}), got {tuple(video.shape)}")

        first_frame, second_frame = video[:, :, :1], video[:, :, 1:2]
        first_emb = self.to_patch_emb_first_frame(first_frame)
        second_emb = self.to_patch_emb_first_frame(second_frame)
        tokens = torch.cat((first_emb, second_emb), dim=1)            # (B, 2, h, w, dim)

        h = self.image_size // self.patch_size
        w = self.image_size // self.patch_size
        video_shape = (b, 2, h, w)

        x = tokens.reshape(b * 2, h * w, self.dim)
        attn_bias = self.spatial_rel_pos_bias(h, w, device=x.device)
        x = self.enc_spatial_transformer(x, video_shape=video_shape, attn_bias=attn_bias)
        x = x.reshape(b, 2, h, w, self.dim)

        x = x.permute(0, 2, 3, 1, 4).contiguous().reshape(b * h * w, 2, self.dim)
        x = self.enc_temporal_transformer(x, video_shape=video_shape)
        x = x.reshape(b, h, w, 2, self.dim).permute(0, 3, 1, 2, 4).contiguous()

        first_tokens = x[:, 0].reshape(b, h * w, self.dim)
        last_tokens = x[:, 1].reshape(b, h * w, self.dim)

        z_e, z_q, indices = self.vq.quantize_pair(first_tokens, last_tokens)
        return {
            "pre_quant": z_e,       # (B, code_seq_len, quant_dim)
            "quantized": z_q,       # (B, code_seq_len, quant_dim)
            "tokens": indices,      # (B, code_seq_len)
        }
