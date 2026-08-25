#!/usr/bin/env python
"""Thin wrapper around the training CLI, intended to be config-driven.

Usage:
    python scripts/train.py --config configs/train_small.yaml --out outputs/results.json
"""

from __future__ import annotations

import sys

from laniakea_hmmp.train.cli import main

if __name__ == "__main__":
    sys.exit(main())
