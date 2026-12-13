"""Allow running as ``python -m visualizer``."""

from __future__ import annotations

from visualizer.main import main

if __name__ == "__main__":
    raise SystemExit(main())
