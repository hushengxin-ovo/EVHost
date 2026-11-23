"""Pytest configuration for the EVHost test suite.

The smoke tests import helpers from ``scripts/``, which is a namespace package
(no ``__init__.py``). Running ``pytest`` directly does not put the repository
root on ``sys.path``, so add it here to make ``import scripts...`` work for both
``pytest`` and ``python -m pytest``.
"""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
