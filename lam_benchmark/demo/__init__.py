"""Model-specific demo adapters (each model lives in its own subfolder: <model>/model.py, adapter.py, run.sh)."""
from .lapa import LAPAAdapter
from .univla import UniVLAAdapter

__all__ = ["LAPAAdapter", "UniVLAAdapter"]
