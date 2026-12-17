"""Standalone Probing investigation toolkit (Python 3.10+)."""
__version__ = "1.2.2"
from .agent import DiagnosisAgent
from .tools.probing import Probing

__all__ = ["DiagnosisAgent", "Probing"]
