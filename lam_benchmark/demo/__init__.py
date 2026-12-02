"""Model-specific demo adapters (each model lives in its own subfolder: <model>/model.py, adapter.py, run.sh)."""
from .lapa import LAPAAdapter

__all__ = ["LAPAAdapter"]
