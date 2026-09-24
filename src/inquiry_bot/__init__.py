"""仮称）問い合わせ自動対応システム（PoC モック実装）。"""

from .config import Settings
from .graph import build_app, run_inquiry

__all__ = ["Settings", "build_app", "run_inquiry"]
