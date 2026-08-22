"""CLI entry for cross-code validation.

  python examples/validate_against_codes.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from validation import main

if __name__ == "__main__":
    main()
