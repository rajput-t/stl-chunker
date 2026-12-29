"""Read finished G-code back: does it stay on the printer, how long does it take, how much plastic?"""
import re
import shutil
from pathlib import Path

WORD = re.compile(r"([XYZEF])(-?\d*\.?\d+)")


def inspect(path, diameter=1.75, density=1.24):
    """Also corrects the header, where CuraEngine alone leaves placeholders."""
    path = Path(path)
    source = open(path, encoding="utf-8", errors="replace")   # read line by line: files reach 200 MB
    with source:
        head = ""
        for line in source:
            if line.startswith(";LAYER:0"):
                break
            head += line
        else:
            raise ValueError(f"{path.name} contains no printed layers")
        stats, new_head = _walk(source, head, diameter, density)
    fixed = path.with_suffix(".tmp")
    with open(path, "rb") as old, open(fixed, "wb") as new:
        for line in old:
            if line.startswith(b";LAYER:0"):
                break
        new.write(new_head.encode() + line)
        shutil.copyfileobj(old, new, 1 << 20)
    fixed.replace(path)
    return stats


def _walk(body, head, diameter, density):
    lo, hi = [1e9] * 3, [-1e9] * 3
    pos = {"X": 0.0, "Y": 0.0, "Z": 0.0, "E": 0.0}
    last_e = re.findall(r"^G1 F\d+ E(-?[\d.]+)", head, re.M)
    pos["E"] = float(last_e[-1]) if last_e else 0.0
    used, seconds, relative = pos["E"], 0.0, False
    for line in body:
        if line.startswith(("G0 ", "G1 ")):
            words = dict(WORD.findall(line.split(";")[0]))
            if relative:
                continue
            old_e = pos["E"]
            for k, v in words.items():
                if k != "F":
                    pos[k] = float(v)
            if "E" in words:
                used += pos["E"] - old_e
                if pos["E"] > old_e and ("X" in words or "Y" in words):
                    for i, k in enumerate("XYZ"):
                        lo[i], hi[i] = min(lo[i], pos[k]), max(hi[i], pos[k])
        elif line.startswith(";TIME_ELAPSED:"):
            seconds = float(line[14:])
        elif line.startswith("G92"):
            for k, v in WORD.findall(line):
                pos[k] = float(v)
        elif line.startswith("G91"):
            relative = True
        elif line.startswith("G90"):
            relative = False
    metres = max(used, 0) / 1000
    for tag, value in (("TIME", f"{seconds:.0f}"), ("Filament used", f" {metres:.5f}m"),
                       *((f"MIN{k}", f"{lo[i]:.3f}") for i, k in enumerate("XYZ")),
                       *((f"MAX{k}", f"{hi[i]:.3f}") for i, k in enumerate("XYZ"))):
        head = re.sub(rf"^;{tag}:.*$", f";{tag}:{value}", head, count=1, flags=re.M)
    grams = metres * 100 * 3.14159265 * (diameter / 20) ** 2 * density
    return {"seconds": seconds, "metres": metres, "grams": grams, "low": lo, "high": hi}, head


def problems(stats, bed, size):
    """Empty when the print stays on the bed and reaches the part's full height."""
    out = []
    if min(stats["low"][:2]) < 0 or stats["high"][0] > bed[0] or stats["high"][1] > bed[1]:
        out.append("prints outside the bed")
    if stats["high"][2] > bed[2]:
        out.append("prints above the printer's height")
    if abs(stats["high"][2] - size[2]) > 0.6:
        out.append(f"G-code is {stats['high'][2]:.1f} mm tall but the part is {size[2]:.1f} mm")
    if any(stats["high"][i] - stats["low"][i] < size[i] - 2.0 for i in (0, 1)):
        out.append("G-code is narrower than the part")
    return out
