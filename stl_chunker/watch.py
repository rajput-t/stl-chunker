"""The "Watch it print" page: plays the G-code back in 3D, then shows the parts joining.

stl-chunker writes it for a whole model. `stl-watch file.gcode ...` makes one for any Cura G-code.
"""
import argparse
import base64
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import toolpath

PAGE = Path(__file__).with_name("watch.html")


def joining(parts, cuts, joined, size):
    """Meshes in model position, plus how far each cut pulls its two sides apart."""
    from .report import _light
    tris = [_light(p) for p in parts]

    def nested(c):   # cuts along the same axis inside either side need room of their own
        inside = [d for d in cuts if d is not c and d.axis == c.axis
                  and set(d.low + d.high) <= set(c.low + c.high) and len(d.low + d.high) < len(c.low + c.high)]
        return 1 + max((nested(d) for d in inside), default=0)
    return {
        "size": [float(s) for s in size],
        "lengths": [len(t) for t in tris],
        "mesh": base64.b64encode(np.concatenate(tris).tobytes()).decode(),
        "cuts": [{"axis": c.axis, "low": c.low, "high": c.high, "gap": nested(c)} for c in cuts],
        "dowels": [[j.cut, j.a, j.b, d, 2 * h - 1, float(x), float(y), float(z)]
                   for j in joined for d, h, x, y, z in j.dowels],
    }


def _convert(job):
    return toolpath.convert(*job)


def write(page, files, bed=(220, 220, 250), title="", assembly=None, diameter=1.75,
          accel=toolpath.ACCEL, jerk=toolpath.JERK, jobs=2, log=print):
    page = Path(page)
    folder = page.with_name(page.stem + "_data")
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.js"):
        old.unlink()
    names = [f.stem for f in files]
    if len(set(names)) < len(names):
        raise ValueError("two G-code files have the same name")
    work = [(f, folder, f"p{i}", diameter, accel, jerk) for i, f in enumerate(files)]
    if len(work) == 1:
        index = [_convert(work[0])]
    else:
        with ProcessPoolExecutor(max(1, min(jobs, len(work)))) as pool:
            index = list(pool.map(_convert, work))
    for entry, name in zip(index, names):
        entry["id"], entry["name"] = entry["name"], name
    data = {"title": title or names[0], "folder": folder.name, "bed": [float(b) for b in bed],
            "parts": index, "assembly": assembly}
    (folder / "index.js").write_text("window.WATCH=" + json.dumps(data, separators=(",", ":")))
    page.write_text(PAGE.read_text(encoding="utf-8").replace("[[FOLDER]]", folder.name), encoding="utf-8")
    log(f"  {page.name}: {sum(f.stat().st_size for f in folder.iterdir()) / 1e6:.0f} MB")


def main(argv=None):
    p = argparse.ArgumentParser(prog="stl-watch", description="Play Cura G-code back in 3D.")
    p.add_argument("gcode", type=Path, nargs="+")
    p.add_argument("-o", "--out", type=Path, help="page to write (default: <first file>_watch.html)")
    p.add_argument("--bed", default="220x220x250", help="printer size in mm")
    a = p.parse_args(argv)
    try:
        bed = [float(n) for n in a.bed.lower().split("x")]
        if len(bed) != 3:
            raise ValueError("--bed must look like 220x220x250")
        out = a.out or a.gcode[0].with_name(a.gcode[0].stem + "_watch.html")
        write(out, a.gcode, bed)
        print(f"Open {out}")
    except (ValueError, OSError) as err:
        sys.exit(f"Stopped: {err}")


if __name__ == "__main__":
    main()
