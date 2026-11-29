"""Print an inventory of every zarr group in the extracted mission `data/` folder.

For each topic: description, frame id, array fields with shape/dtype, number of
samples, time span and median sample interval.

Usage:
    python scripts/inventory_data.py            # default mission
    python scripts/inventory_data.py --md out.md # also write a markdown table
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import zarr

from realityview.paths import extracted_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--md", help="optional markdown output path")
    args = ap.parse_args()

    root = zarr.open_group(str(extracted_dir() / "data"), mode="r")
    rows = []
    for name in sorted(root.group_keys()):
        g = root[name]
        fields = {k: (tuple(g[k].shape), str(g[k].dtype)) for k in g.array_keys()}
        n = t0 = t1 = dt = None
        if "timestamp" in g:
            ts = g["timestamp"][:]
            n = len(ts)
            if n > 1:
                t0, t1, dt = float(ts[0]), float(ts[-1]), float(np.median(np.diff(ts)))
        desc = g.attrs.get("description", "")
        frame = g.attrs.get("frame_id", "")
        rows.append((name, desc, frame, n, t0, t1, dt, fields))
        span = f"{t1 - t0:.1f}s" if t0 is not None else "-"
        rate = f"{1 / dt:.1f}Hz" if dt else "-"
        print(f"## {name}  [{frame}]  n={n} span={span} rate={rate}  {desc}")
        for k, (shape, dtype) in fields.items():
            print(f"     {k:28s} {str(shape):22s} {dtype}")

    if args.md:
        Path(args.md).parent.mkdir(parents=True, exist_ok=True)
        with open(args.md, "w") as f:
            f.write("| topic | frame | n | rate | fields | description |\n|---|---|---|---|---|---|\n")
            for name, desc, frame, n, t0, t1, dt, fields in rows:
                rate = f"{1 / dt:.1f} Hz" if dt else "-"
                flds = ", ".join(f"`{k}`{list(s[1:]) if len(s) > 1 else ''}" for k, (s, _) in fields.items())
                f.write(f"| {name} | {frame} | {n} | {rate} | {flds} | {desc} |\n")
        print("wrote", args.md)


if __name__ == "__main__":
    main()
