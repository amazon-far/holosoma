"""holosoma-tracker tests: collected only where the package is installed (e.g. ``bash scripts/setup_tracker.sh``)."""

from __future__ import annotations

import importlib.util

collect_ignore_glob = ["*"] if importlib.util.find_spec("holosoma_tracker") is None else []
