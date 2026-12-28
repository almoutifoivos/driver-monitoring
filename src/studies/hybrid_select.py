"""Backward-compatible entry point for the RGH inner-selection script.

The reliability-gated hybrid replaced the old hard-override selector; this
wrapper runs :mod:`rgh_select` unchanged so existing command lines keep
working.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

# The shared modules are one folder up, in src/.
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
THESIS_ROOT = SRC_ROOT.parent
for _path in (str(THESIS_ROOT), str(SRC_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from rgh_select import main  # noqa: E402


if __name__ == "__main__":
    main()
