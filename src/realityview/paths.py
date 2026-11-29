"""Where things live. Override with environment variables.

RRV_DATASET_ROOT  folder that holds GrandTour missions (read-only raw data)
                  default: ~/dataset/grand_tour
RRV_MISSION       mission name, default: 2024-11-04-10-57-34
RRV_WORK_DIR      folder for extracted data and outputs (git-ignored)
                  default: the repository root
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

DATASET_ROOT = Path(os.environ.get("RRV_DATASET_ROOT", "~/dataset/grand_tour")).expanduser()
MISSION = os.environ.get("RRV_MISSION", "2024-11-04-10-57-34")
WORK_DIR = Path(os.environ.get("RRV_WORK_DIR", REPO_ROOT)).expanduser()


def raw_mission_dir(mission: str = MISSION) -> Path:
    """Original downloaded mission folder. Treat as read-only."""
    return DATASET_ROOT / mission


def extracted_dir(mission: str = MISSION) -> Path:
    """Where tars are extracted to (never inside the raw folder)."""
    return WORK_DIR / "extracted" / mission


def outputs_dir() -> Path:
    d = WORK_DIR / "outputs"
    d.mkdir(parents=True, exist_ok=True)
    return d
