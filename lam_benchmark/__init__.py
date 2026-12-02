"""LAM OOD Generalization Benchmark for paired RoboTwin LeRobot v3 datasets."""
from .adapter import BaseLAMAdapter, extract_features
from .manifest import build_manifest, load_manifest
from .metrics import evaluate_latents, format_markdown_report
from .protocol import PROTOCOL_VERSION, protocol_dict

__all__ = [
    "BaseLAMAdapter",
    "PROTOCOL_VERSION",
    "build_manifest",
    "evaluate_latents",
    "extract_features",
    "format_markdown_report",
    "load_manifest",
    "protocol_dict",
]
