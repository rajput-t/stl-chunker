"""Turn G-code into small files a browser can play back.

Every point is 12 bytes: x, y, z (1/200 mm, shifted by 20 mm), line width (1/100 mm), kind of move
and line height, and the time the nozzle gets there (ms). Two versions are written:
  d  every move, shown around the layer being printed
  s  the outer shell only, shown for the finished layers underneath, where the inside is hidden
"""
import base64
import re
from pathlib import Path

import numpy as np

KINDS = {"WALL-OUTER": 1, "WALL-INNER": 2, "SKIN": 3, "FILL": 4, "SUPPORT": 5, "SUPPORT-INTERFACE": 5,
         "SKIRT": 6, "PRIME-TOWER": 6}
SHELL = (1, 3, 5, 6)
POINT = np.dtype([("xyz", "<u2", 3), ("width", "u1"), ("kind", "u1"), ("time", "<u4")])
CHUNK = 120_000          # points per file
ACCEL, JERK = 500.0, 8.0  # Ender 3 firmware defaults, used when the caller does not know better


def layers(path):
    """Yield (points, cura_time) per layer; points are x, y, z, e, speed, kind for every move."""
    x = y = z = e = 0.0
    speed, kind, relative, relative_e, rows, started, clock = 50.0, 4, False, False, [], False, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            head = line[:3]
            if head == "G1 " or head == "G0 ":
                if relative:
                    continue
                old = e
                for word in line.split(";", 1)[0].split()[1:]:
                    k = word[0]
                    if k == "X":
                        x = float(word[1:])
                    elif k == "Y":
                        y = float(word[1:])
                    elif k == "E":
                        e = old + float(word[1:]) if relative_e else float(word[1:])
                    elif k == "Z":
                        z = float(word[1:])
                    elif k == "F":
                        speed = float(word[1:]) / 60
                if started:
                    rows.append((x, y, z, e, speed, kind if e > old else 0))
            elif head[0] == ";":
                if line.startswith(";TYPE:"):
                    kind = KINDS.get(line[6:].strip(), 4)
                elif line.startswith(";TIME_ELAPSED:"):
                    clock = float(line[14:])
                elif line.startswith(";LAYER:"):
                    if rows:
                        yield np.array(rows), clock
                    else:
                        rows = []
                    # the next layer starts where this one stopped
                    rows, started, clock = [(x, y, z, e, speed, 0)], True, None
            elif head == "G92":
                m = re.search(r"E(-?[\d.]+)", line)
                if m:
                    old_e, e = e, float(m[1])
                    if rows:   # keep the running total continuous
                        rows = [(a, b, c, d - old_e + e, s, k) for a, b, c, d, s, k in rows]
            elif head in ("M82", "M83"):
                relative_e = head == "M83"
            elif head in ("G90", "G91"):
                relative = head == "G91"
    if len(rows) > 1:
        yield np.array(rows), clock


def move_times(p, accel=ACCEL, jerk=JERK):
    """Seconds per move: speed up, cruise, slow down, with corners taken at a jerk-limited speed."""
    step = np.diff(p[:, :3], axis=0)
    length = np.linalg.norm(step, axis=1)
    top = np.maximum(p[1:, 4], 0.1)
    way = step / np.maximum(length, 1e-9)[:, None]
    turn = np.linalg.norm(way[1:] - way[:-1], axis=1)      # 0 straight on, 2 full reversal
    corner = np.minimum(np.minimum(top[1:], top[:-1]), jerk / np.maximum(turn, 1e-3))
    still = (length[1:] < 1e-6) | (length[:-1] < 1e-6)
    corner[still] = 0
    v0, v1 = np.r_[0.0, corner], np.r_[corner, 0.0]
    peak = np.minimum(top, np.sqrt(accel * length + (v0 ** 2 + v1 ** 2) / 2))
    peak = np.maximum(np.maximum(peak, np.maximum(v0, v1)), 1e-6)
    ramps = (2 * peak - v0 - v1) / accel
    cruise = np.maximum(length - (2 * peak ** 2 - v0 ** 2 - v1 ** 2) / (2 * accel), 0) / peak
    only_e = np.abs(np.diff(p[:, 3])) / top
    return np.where(length > 1e-6, ramps + cruise, only_e)


def thin(p, tolerance, passes):
    """Drop points that lie on the line between their neighbours, a few at a time."""
    for turn in range(passes):
        if len(p) < 4:
            break
        a, b, c = p[:-2], p[1:-1], p[2:]
        ab, ac = b[:, :3] - a[:, :3], c[:, :3] - a[:, :3]
        bc = c[:, :3] - b[:, :3]
        off = np.linalg.norm(np.cross(ab, ac), axis=1) / np.maximum(np.linalg.norm(ac, axis=1), 1e-9)
        drop = (off < tolerance) & ((ab * bc).sum(1) >= 0) & (b[:, 5] == c[:, 5])
        drop &= np.arange(len(b)) % 2 == turn % 2
        if not drop.any() and turn % 2:
            break
        p = p[np.r_[True, ~drop, True]]
    return p


def outside(p):
    """Only the moves that stay visible once the layer is covered; the rest becomes a jump."""
    seen = np.isin(p[1:, 5], SHELL)
    ends, starts = np.r_[False, seen], np.r_[seen, False]
    p = p.copy()
    p[~ends, 5] = 0
    return p[ends | starts]


def pack(p, height, area):
    out = np.zeros(len(p), POINT)
    out["xyz"] = np.clip(np.rint((p[:, :3] + [20, 20, 0]) * 200), 0, 65535)
    length = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1)
    width = np.r_[0, np.diff(p[:, 3]) * area / np.maximum(length * height, 1e-6)]
    out["width"] = np.clip(np.where(p[:, 5] > 0, np.clip(width, 0.2, 1.2), 0) * 100, 0, 255)
    out["kind"] = p[:, 5].astype(np.uint8) | (np.uint8(np.clip(round(height / 0.02), 1, 31)) << 3)
    out["time"] = np.rint(p[:, 6] * 1000)
    return out


class _Writer:
    def __init__(self, folder, name, stream):
        self.folder, self.name, self.stream = folder, name, stream
        self.files, self.waiting, self.count = [], [], 0

    def add(self, layer, points, begins, ends):
        if not self.waiting:
            self.info = {"layer": layer, "t0": begins, "first": []}
        self.info["first"].append(self.count)
        self.info["t1"] = ends
        self.waiting.append(points)
        self.count += len(points)
        if self.count >= CHUNK:
            self.flush()

    def flush(self):
        if not self.waiting:
            return
        data = base64.b64encode(np.concatenate(self.waiting).tobytes()).decode()
        number = len(self.files)
        # A script, not a data file: pages opened by double-click may not read data files.
        (self.folder / f"{self.name}_{self.stream}{number}.js").write_text(
            f'CHUNK("{self.name}","{self.stream}",{number},"{data}")')
        self.files.append({**self.info, "count": self.count})
        self.waiting, self.count = [], 0


def convert(path, folder, name=None, diameter=1.75, accel=ACCEL, jerk=JERK):
    """Write the playback files for one G-code file and return their index."""
    path, folder = Path(path), Path(folder)
    name = name or path.stem
    folder.mkdir(parents=True, exist_ok=True)
    area = np.pi * diameter ** 2 / 4
    detail, shell = _Writer(folder, name, "d"), _Writer(folder, name, "s")
    now, below, tops, starts, reach = 0.0, 0.0, [], [], 0.0
    for number, (p, clock) in enumerate(layers(path)):
        dt = move_times(p, accel, jerk)
        if clock is not None and clock > now and dt.sum() > 0:
            dt *= (clock - now) / dt.sum()    # agree with Cura's own estimate, layer by layer
        times = now + np.r_[0, np.cumsum(dt)]
        printing = p[:, 5] > 0
        top = float(np.median(p[printing, 2])) if printing.any() else below + 0.2
        if printing.any():
            reach = max(reach, float(np.ptp(p[printing, :2], axis=0).max()))
        height = top - below if 0.03 < top - below < 0.62 else 0.2
        p = np.column_stack([p, times])
        fine = thin(p, 0.03, 8)
        detail.add(number, pack(fine, height, area), now, float(times[-1]))
        rough = outside(thin(p, 0.04, 12))
        if len(rough):
            shell.add(number, pack(rough, height, area), now, float(times[-1]))
        tops.append(round(top, 3))
        starts.append(round(now, 2))
        now, below = float(times[-1]), max(top, below)
    if not tops:
        raise ValueError(f"{path.name} contains no printed layers")
    detail.flush()
    shell.flush()
    return {"name": name, "seconds": now, "reach": round(reach), "z": tops, "start": starts, "d": detail.files, "s": shell.files}
