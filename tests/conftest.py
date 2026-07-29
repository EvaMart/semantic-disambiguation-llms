"""
Stub heavy optional dependencies that are not installed in the local dev
environment (they are only available on MN5).  The stub must be in place
before any src module that imports those packages is loaded by pytest.
"""

from __future__ import annotations

import sys
from unittest.mock import MagicMock

for _pkg in ("transformers", "accelerate"):
    try:
        __import__(_pkg)
    except ImportError:
        sys.modules[_pkg] = MagicMock()
