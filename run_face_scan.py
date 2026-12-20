"""Launch D405 FaceScan: RGB-D face circumference + local VLM assistant."""

from __future__ import annotations

import sys

from face_scan.app import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
