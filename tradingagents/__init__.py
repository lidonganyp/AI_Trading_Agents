import os
os.environ.setdefault("PYTHONUTF8", "1")

from .runtime_warnings import suppress_known_runtime_warnings

suppress_known_runtime_warnings()
