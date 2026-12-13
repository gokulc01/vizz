"""Allow running as ``python -m vizz``."""

from __future__ import annotations

from vizz.main import main

if __name__ == "__main__":
    raise SystemExit(main())
