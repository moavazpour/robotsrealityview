"""Read GrandTour camera images by frame index.

images/<cam>.tar contains <cam>/NNNNNN.jpeg; NNNNNN is the row index into
data/<cam>/timestamp. Frames are read from the extracted sample folder if
present, otherwise straight out of the (uncompressed) tar via a member index,
so no full extraction is needed.
"""

from __future__ import annotations

import tarfile
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from .paths import extracted_dir, raw_mission_dir


class ImageReader:
    def __init__(self, cam: str):
        self.cam = cam
        self.tar_path = raw_mission_dir() / "images" / f"{cam}.tar"
        self.extracted = extracted_dir() / "images" / cam
        self._tar: tarfile.TarFile | None = None
        self._members: dict[int, tarfile.TarInfo] | None = None

    def _index(self) -> dict[int, tarfile.TarInfo]:
        if self._members is None:
            self._tar = tarfile.open(self.tar_path, "r:")
            self._members = {
                int(Path(m.name).stem): m for m in self._tar.getmembers() if m.isfile()
            }
        return self._members

    def __len__(self) -> int:
        return len(self._index())

    def read_bytes(self, idx: int) -> bytes:
        p = self.extracted / f"{idx:06d}.jpeg"
        if p.exists():
            return p.read_bytes()
        m = self._index()[idx]
        return self._tar.extractfile(m).read()

    def read(self, idx: int) -> np.ndarray:
        """RGB uint8 image (H, W, 3)."""
        buf = np.frombuffer(self.read_bytes(idx), np.uint8)
        return cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


@lru_cache(maxsize=None)
def reader(cam: str) -> ImageReader:
    return ImageReader(cam)
