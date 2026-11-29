"""Contact sheet: rows = timestamps spread over the mission, columns = left | front | right.

Usage:
    python scripts/contact_sheet.py                  # 6 rows -> outputs/contact_sheet.jpg
    python scripts/contact_sheet.py --rows 8 --width 480
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import cv2
import numpy as np

from realityview.grandtour import timestamps
from realityview.images import reader
from realityview.paths import outputs_dir

ORDER = ("hdr_left", "hdr_front", "hdr_right")  # spatial order as seen from the robot


def label(img: np.ndarray, text: str) -> np.ndarray:
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--width", type=int, default=480, help="tile width in px")
    ap.add_argument("--out", default=str(outputs_dir() / "contact_sheet.jpg"))
    args = ap.parse_args()

    ts = timestamps("hdr_front")
    n = len(ts)
    idxs = np.linspace(0, n - 1, args.rows).round().astype(int)
    # snap to every-25th frames so the extracted sample is used when available
    idxs = (idxs // 25) * 25
    h = int(args.width * 1280 / 1920)
    rows = []
    for i in idxs:
        tiles = []
        for cam in ORDER:
            img = cv2.resize(reader(cam).read(int(i)), (args.width, h), interpolation=cv2.INTER_AREA)
            tiles.append(label(img, cam))
        utc = datetime.fromtimestamp(ts[i], timezone.utc).strftime("%H:%M:%S")
        row = np.concatenate(tiles, 1)
        cv2.putText(row, f"#{i}  t={ts[i] - ts[0]:6.1f}s  {utc} UTC", (args.width + 8, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2, cv2.LINE_AA)
        rows.append(row)
    sheet = np.concatenate(rows, 0)
    cv2.imwrite(args.out, cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("wrote", args.out, sheet.shape)


if __name__ == "__main__":
    main()
