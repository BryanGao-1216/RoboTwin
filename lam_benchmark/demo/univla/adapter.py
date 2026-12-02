"""UniVLA Stage-2 LAM benchmark adapter for official `lam-stage-2.ckpt`."""
from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from lam_benchmark.adapter import BaseLAMAdapter

from .model import UniVLAStage2Encoder


class UniVLAAdapter(BaseLAMAdapter):
    """Evaluate official UniVLA Stage-2 LAM (`lam-stage-2.ckpt`) on lam_benchmark.

    Args:
        checkpoint: Path to official `lam-stage-2.ckpt`.
        representation: Which latent vector to evaluate:
            - `"quantized"` (default): task-centric post-VQ embeddings `z_q` (`4×128 = 512D`) + task-centric `tokens` (`4`).
            - `"pre_quant"`: task-centric continuous embeddings `z_action` (`512D`) right before VQ quantization.
            - `"uncontrollable"`: Stage-1 task-irrelevant branch `z_q_uncontrol` (`512D`) + `tokens_uncontrol` (useful diagnostic ablation).
        camera: LeRobot camera key (default: `"observation.images.cam_high"`).
        device: `"cuda"` (auto-falls back to `"cpu"` if CUDA unavailable) or `"cpu"`.
        image_size: Input resolution for DINOv2-ViT-B/14 (default: `224`, matching `lam-stage-2.yaml`).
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
        image_size: int = 224,
        name: str | None = None,
    ):
        if representation not in ("quantized", "pre_quant", "uncontrollable"):
            raise ValueError(
                f"representation must be 'quantized', 'pre_quant', or 'uncontrollable', got '{representation}'"
            )

        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        self.camera = camera
        self.cameras = (camera,)
        self.representation = representation
        self.image_size = int(image_size)
        self.model, self.model_cfg = UniVLAStage2Encoder.from_checkpoint(
            checkpoint, device=self.device,
        )
        self.name = name or f"univla_lam_stage2_{representation}"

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
        # Stack into (B, 2, 3, 224, 224) matching UniVLA vq_encode input format
        videos = torch.stack((img_start, img_end), dim=1)
        out = self.model.encode_video_pair(videos)

        latent = out[self.representation]
        latent_flat = latent.reshape(latent.shape[0], -1).cpu().numpy().astype(np.float32)
        tok_key = "tokens_uncontrol" if self.representation == "uncontrollable" else "tokens"
        tokens = out[tok_key].cpu().numpy().astype(np.int64)
        return {"latent": latent_flat, "tokens": tokens}
