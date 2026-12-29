"""stl-chunker model.stl  ->  parts, dowels, Cura G-code and an assembly page."""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import gcode, joints, mesh, orient, plan, report, source, thicken, watch
from .cura import CuraError, Profile

SIDES = {"-x": "left", "+x": "right", "-y": "front", "+y": "back", "-z": "bottom", "+z": "top"}


def arguments(argv):
    p = argparse.ArgumentParser(prog="stl-chunker", description=__doc__)
    p.add_argument("model", help="file, link to a file, or link to a page that has one")
    p.add_argument("-o", "--out", type=Path, help="output folder (default: <model>_print beside the model)")
    p.add_argument("--scale", type=float, default=1.0, help="resize first; use 25.4 for a model in inches")
    p.add_argument("--size", default="200x200x230", help="largest part, WIDTHxDEPTHxHEIGHT in mm")
    p.add_argument("--clearance", type=float, default=0.2, help="gap around each dowel, per side, in mm")
    p.add_argument("--detail", type=float, default=0.05, help="mesh simplification tolerance in mm; 0 = off")
    p.add_argument("--thicken", type=float, default=0, metavar="MM",
                   help="add wall on the inside of a thin open shell such as a helmet; 9 makes room for dowels")
    p.add_argument("--cut", action="append", default=[], metavar="WHERE",
                   help="choose a cut yourself: y=160, x (best spot near the middle), or x@y>160 "
                        "(only the piece beyond y=160). Can be repeated; more cuts are added only if needed")
    p.add_argument("--plan-only", action="store_true", help="cut and show the plan, but skip the slow slicing")
    p.add_argument("--jobs", type=int, default=2, help="parts sliced at once; more needs more memory")
    p.add_argument("--no-watch", action="store_true", help="skip the page that plays the print back in 3D")
    p.add_argument("--printer", help="printer name in Cura (default: the first one)")
    p.add_argument("--cura", type=Path, help="Cura install folder")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override one Cura setting, e.g. --set adhesion_type=brim")
    return p.parse_args(argv)


def steps(cuts, joined):
    """Undo the cuts in reverse: each step pushes finished halves together along one line."""
    group = {}
    out = []
    for number in reversed(range(len(cuts))):
        cut = cuts[number]
        find = lambda side: sorted({tuple(group.get(i, (i,))) for i in side})
        here = [j for j in joined if j.cut == number]
        out.append({"axis": "xyz"[cut.axis], "low": find(cut.low), "high": find(cut.high),
                    "dowels": sum(len(j.dowels) for j in here), "area": sum(j.area for j in here),
                    "stress": cut.stress, "pairs": [(j.a, j.b, len(j.dowels), j.area) for j in here]})
        everyone = tuple(sorted(cut.low + cut.high))
        for i in everyone:
            group[i] = everyone
    return out


def run(a):
    began = time.time()
    try:
        limits = tuple(float(n) for n in a.size.lower().split("x"))
        orders = [plan.parse_cut(c) for c in a.cut]
        overrides = dict(item.split("=", 1) for item in a.set)
        assert len(limits) == 3 and min(limits) > 40
    except (ValueError, AssertionError) as err:
        sys.exit(str(err) if "--cut" in str(err) else "--size must look like 200x200x230 (each over 40) and --set like key=value")
    profile = Profile(a.cura, a.printer, overrides)
    unknown = [k for k in overrides if k not in profile.defs]
    if unknown:
        sys.exit(f"Cura has no setting called {', '.join(unknown)}")
    bed = tuple(float(profile.get(f"machine_{k}")) for k in ("width", "depth", "height"))
    if any(l > b for l, b in zip(limits, bed)):
        sys.exit(f"--size is larger than the printer in Cura ({bed[0]:g} x {bed[1]:g} x {bed[2]:g} mm)")
    cfg = plan.Config(limits=limits, clearance=a.clearance, support_angle=float(profile.get("support_angle")))

    a.model = source.fetch(a.model, Path.cwd(), print)
    print(f"Reading {a.model.name}")
    model, notes = mesh.load(a.model, a.scale, a.detail)
    for n in notes:
        print("  " + n)
    if a.thicken > 0:
        print("Thickening the inside")
        model = thicken.thicken(model, a.thicken)
        notes.append(f"walls thickened by {a.thicken:g} mm on the inside; the outside is unchanged")
    if overrides:
        notes.append("changed from your Cura profile: " + ", ".join(f"{k}={v}" for k, v in overrides.items()))
    size = mesh.dims(model)
    print("Choosing cuts")
    parts, cuts, crumbs = plan.split(model, cfg, orders=orders)
    if crumbs:
        notes.append(f"{len(crumbs)} loose crumbs left out ({sum(crumbs):.0f} mm3 in total)")
    whole = sum(p.volume() for p in parts) + sum(crumbs)
    if abs(whole - model.volume()) > 1e-3 * model.volume():
        sys.exit("The parts do not add up to the model; stopping before anything is printed.")
    parts, joined = joints.connect(parts, cuts, cfg)
    plates, counts = joints.dowel_plates(joined, cfg)
    if len(cuts) > len(orders) > 0:
        print("  more cuts than you asked for were needed to fit the printer")
    print(f"  {len(parts)} parts, {len(joined)} joints, {sum(counts.values())} dowels")

    out = a.out or a.model.with_name(a.model.stem + "_print")
    for sub in ("stl", "gcode"):
        (out / sub).mkdir(parents=True, exist_ok=True)
        for old in [*(out / sub).glob("part_*.*"), *(out / sub).glob("dowels_*.*")]:
            old.unlink()   # results of an earlier run would mix with the new parts

    rows = []
    for i, part in enumerate(parts):
        best = orient.poses(part, cfg.limits, cfg.support_angle)
        if not best:
            sys.exit(f"Part {i + 1} does not fit the printer in any direction.")
        pose = best[0]
        laid = orient.lay_down(part, pose.side, pose.spin)
        name = f"part_{i + 1:02d}"
        mesh.save(laid, out / "stl" / f"{name}.stl")
        warn = []
        if profile.get("adhesion_type") in ("none", "skirt") and (pose.contact < 400 or pose.slender > 3):
            warn.append("small or tall footprint: a brim is advised")
        if len(part.decompose()) > 1:
            warn.append("falls into separate pieces")
        rows.append({"name": name, "size": mesh.dims(laid).tolist(), "side": SIDES[pose.side],
                     "support": pose.support, "contact": pose.contact, "warn": warn})
    for i, plate in enumerate(plates):
        flat = orient.lay_down(plate, "-z")
        name = f"dowels_{i + 1:02d}"
        mesh.save(flat, out / "stl" / f"{name}.stl")
        rows.append({"name": name, "size": mesh.dims(flat).tolist(), "side": "bottom",
                     "support": 0.0, "contact": 0.0, "warn": []})

    if not a.plan_only:
        print(f"Slicing with Cura, printer '{profile.printer}': {len(rows)} files")
        profile.resolved()   # work the settings out once, before the threads share them

        def one(row):
            target = out / "gcode" / f"{row['name']}.gcode"
            profile.slice(out / "stl" / f"{row['name']}.stl", target)
            stats = gcode.inspect(target, float(profile.get("material_diameter")))
            row.update({k: stats[k] for k in ("seconds", "metres", "grams")})
            row["stop"] = gcode.problems(stats, bed, row["size"])
            row["warn"] += row["stop"]
            print(f"  {row['name']}: {report.clock(row['seconds'])}, {row['grams']:.0f} g"
                  + "".join(f"  ! {w}" for w in row["warn"]), flush=True)
        with ThreadPoolExecutor(max(1, a.jobs)) as pool:
            list(pool.map(one, rows))

    for j in joined:
        if not j.dowels:
            notes.append(f"part_{j.a + 1:02d} and part_{j.b + 1:02d} meet on {j.area:.0f} mm2, "
                         "too narrow for a dowel: glue only")
    data = {"model": a.model.name, "size": size.tolist(), "notes": notes, "parts": rows,
            "steps": steps(cuts, joined), "dowels": [[d, 2 * h - 1, n] for (d, h), n in counts.items()],
            "cuts": [{"axis": "xyz"[c.axis], "at": c.pos, "tried": c.tried, "terms": c.terms} for c in cuts],
            "cura": {k: profile.get(k) for k in ("layer_height", "infill_sparse_density", "infill_pattern",
                     "wall_line_count", "material_print_temperature", "material_bed_temperature",
                     "adhesion_type", "support_enable")}, "printer": profile.printer}
    (out / "plan.json").write_text(json.dumps(data, indent=1))
    if not a.plan_only and not a.no_watch:
        print("Preparing the 3D playback")
        watch.write(out / "watch.html", [out / "gcode" / f"{r['name']}.gcode" for r in rows], bed, a.model.stem,
                    watch.joining(parts, cuts, joined, size), float(profile.get("material_diameter")),
                    float(profile.get("machine_acceleration")), float(profile.get("machine_max_jerk_xy")), a.jobs)
        data["watch"] = True
    else:
        (out / "watch.html").unlink(missing_ok=True)   # would show an earlier run
    report.write(out / "assembly.html", data, parts)
    print(f"Done in {time.time() - began:.0f} s. Open {out / 'assembly.html'}")
    bad = [r["name"] for r in rows if r.get("stop")]
    if bad:
        sys.exit(f"Do not print yet: check {', '.join(bad)}")
    return data


def main(argv=None):
    try:
        run(arguments(argv))
    except (CuraError, mesh.MeshError, FileNotFoundError, ValueError, RuntimeError) as err:
        sys.exit(f"Stopped: {err}")
    except MemoryError:
        sys.exit("Stopped: the computer ran out of memory. Close other programs (a loaded Ollama model "
                 "can hold several GB), or simplify the model first.")


if __name__ == "__main__":
    main()
