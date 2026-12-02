"""Dashboard check: renders every page under both models and exercises the what-if tools.

    python scripts/manual_inspection_qa.py
"""
import sys
from pathlib import Path

import pytest

if __name__ == "__main__":
    sys.exit(pytest.main(["-v", str(Path(__file__).resolve().parents[1] / "tests" / "test_dashboard.py")]))
