"""Run repository test modules, including directories without __init__.py."""
from pathlib import Path
import sys
import unittest

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
modules = [str(p.relative_to(root).with_suffix("")).replace("/", ".")
           for area in ("agent", "agent_next", "agent_research", "benchmark")
           for p in sorted((root / area).rglob("test_*.py"))]
if not modules:
    raise SystemExit("No tests found")
suite = unittest.defaultTestLoader.loadTestsFromNames(modules)
raise SystemExit(not unittest.TextTestRunner().run(suite).wasSuccessful())
