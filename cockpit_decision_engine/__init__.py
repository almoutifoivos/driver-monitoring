"""Local LangGraph decision layer for the automotive cockpit DMS.

The package is intentionally split into:

* ``config`` / ``state`` / ``policy`` - deterministic contracts and safety rules
* ``nodes``                          - the three graph nodes
* ``ingest``                         - synthetic + real DMD video streams
* ``graph`` / ``main``               - orchestration and reporting
"""

from .config import MODEL_NAME

__all__ = ["MODEL_NAME"]
