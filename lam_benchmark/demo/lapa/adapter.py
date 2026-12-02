"""LAPA LAQ benchmark adapter for official `laq_openx.pt` checkpoints."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lam_benchmark.adapter import BaseLAMAdapter

from .model import LAPALAQEncoder


class LAPAAdapter(BaseLAMAdapter):
    """Evaluate official LAPA LAQ `.pt` checkpoints on lam_benchmark.

    Args:
        checkpoint: Path to the official LAPA LAQ `.pt` file (e.g. `laq_openx.pt`).
        representation: Which latent vector to evaluate:
            - `"quantized"` (default): post-NSVQ codebook embeddings `z_q` (shape `(B, 4*32=128)` for `laq_openx.pt`).
            - `"pre_quant"`: continuous encoder difference `z_e` right before NSVQ quantization (shape `(B, 128)`).
        camera: LeRobot camera key (default: `"observation.images.cam_high"`).
        device: `"cuda"` (auto-falls back to `"cpu"` if CUDA unavailable) or `"cpu"`.
        image_size: Target resize dimension expected by LAPA LAQ (default: `256`).
        name: Optional display name override for reports.
    """

    input_mode = "pair"

    def __init__(
        self,
        checkpoint: str,
        *,
        representation: str = "quantized",
        camera: str = "observation.images.cam_high",
        device: str = "cuda",
        image_size: int = 256,
        name: str | None = None,
    ):
        if representation not in ("quantized", "pre_quant"):
            raise ValueError(f"representation must be 'quantized' or 'pre_quant', got '{representation}'")

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.camera = camera
        self.cameras = (camera,)
        self.representation = representation
        self.image_size = int(image_size)
        self.model, self.model_cfg = LAPALAQEncoder.from_checkpoint(
            checkpoint, image_size=self.image_size, device=self.device,
        )
        self.name = name or f"lapa_laq_{representation}"

    def _preprocess(self, images_uint8: np.ndarray) -> torch.Tensor:
        """Convert (B, H, W, 3) uint8 RGB to (B, 3, image_size, image_size) float32 in [0, 1]."""
        x = torch.from_numpy(np.ascontiguousarray(images_uint8)).to(self.device, dtype=torch.float32)
        x = x.permute(0, 3, 1, 2) / 255.0
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(
                x,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return x

    @torch.no_grad()
    def encode_batch(self, batch: dict[str, Any]) -> dict[str, np.ndarray]:
        img_start = self._preprocess(batch["images_start"][self.camera])
        img_end = self._preprocess(batch["images_end"][self.camera])
        # Stack into (B, 3, 2, H, W) matching official LAPA LAQ input format
        video = torch.stack((img_start, img_end), dim=2)
        out = self.model.encode_video_pair(video)
        latent = out[self.representation]                           # (B, code_seq_len, quant_dim)
        latent_flat = latent.reshape(latent.shape[0], -1).cpu().numpy().astype(np.float32)
        tokens = out["tokens"].cpu().numpy().astype(np.int64)       # (B, code_seq_len)
        return {"latent": latent_flat, "tokens": tokens}
