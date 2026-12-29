import json

import numpy as np
import pytest
import trimesh
from manifold3d import CrossSection, Manifold

from stl_chunker import cli, cura, gcode, joints, mesh, orient, plan, thicken, toolpath, watch

SMALL = plan.Config(limits=(60.0, 60.0, 70.0))


def table():
    top = Manifold.cube((150, 90, 12)).translate((0, 0, 78))
    legs = [Manifold.cube((16, 16, 79)).translate((x, y, 0)) for x in (4, 130) for y in (4, 70)]
    for leg in legs:
        top = top + leg
    return top


def quiet(*_):
    pass


@pytest.mark.parametrize("model", [Manifold.cube((170, 100, 90)), table(),
                                   Manifold.sphere(85, 96)], ids=["block", "table", "ball"])
def test_parts_fit_add_up_and_join(model):
    parts, cuts, crumbs = plan.split(model, SMALL, quiet)
    assert all(orient.poses(p, SMALL.limits) for p in parts)
    assert sum(p.volume() for p in parts) + sum(crumbs) == pytest.approx(model.volume(), rel=1e-4)
    drilled, joined = joints.connect(parts, cuts, SMALL)
    # every part is held by at least one doweled joint, and all parts end up connected
    linked = {0}
    for _ in parts:
        linked |= {i for j in joined if j.dowels and {j.a, j.b} & linked for i in (j.a, j.b)}
    assert linked == set(range(len(parts)))
    # a real dowel slides into both parts without touching, and the wall behind the hole is intact
    for j in joined:
        for d, depth, x, y, z in j.dowels:
            axis = cuts[j.cut].axis
            at = (x, y, z)
            uv = {0: (y, z), 1: (z, x), 2: (x, y)}[axis]
            peg = joints._rod(axis, *uv, at[axis], d / 2, depth - 0.5)
            wall = joints._rod(axis, *uv, at[axis], d / 2 + SMALL.wall / 2, depth + SMALL.wall / 2)
            for i in (j.a, j.b):
                assert (peg ^ drilled[i]).volume() < 1e-3
            missing = wall.volume() - (wall ^ parts[j.a]).volume() - (wall ^ parts[j.b]).volume()
            assert missing < 0.03 * wall.volume()
    assert all(len(p.decompose()) == 1 for p in drilled)


def test_cut_avoids_a_hidden_cavity():
    # The middle, where a plain grid would cut, is hollow with 2 mm walls.
    model = Manifold.cube((100, 50, 50)) - Manifold.cube((16, 46, 46)).translate((42, 2, 2))
    _, cuts, _ = plan.split(model, SMALL, quiet)
    assert not 41 < cuts[0].pos < 59


def test_joining_order_builds_the_whole_model():
    parts, cuts, _ = plan.split(Manifold.cube((170, 100, 90)), SMALL, quiet)
    _, joined = joints.connect(parts, cuts, SMALL)
    order = cli.steps(cuts, joined)
    built = [set(sum((list(g) for g in s["low"] + s["high"]), [])) for s in order]
    assert built[-1] == set(range(len(parts)))
    done = set()
    for s in order:   # anything already joined arrives as a finished group
        for g in s["low"] + s["high"]:
            assert len(g) == 1 or tuple(g) in done
        done.add(tuple(sorted(i for g in s["low"] + s["high"] for i in g)))


def test_flat_slab_is_not_cut_into_parts_that_must_stand_on_edge():
    parts, _, _ = plan.split(Manifold.cube((130, 90, 12)), SMALL, quiet)
    assert all(orient.poses(p, SMALL.limits)[0].height < 13 for p in parts)


def test_thickening_a_dome_only_grows_inwards():
    ball = Manifold.sphere(40, 64) - Manifold.sphere(38, 64)
    dome = ball.trim_by_plane((0, 0, 1), 0)
    thick = thicken.thicken(dome, 6)
    outer = Manifold.sphere(40, 64).trim_by_plane((0, 0, 1), 0)
    assert (thick - outer).volume() < 1                      # nothing sticks out
    assert len(thick.decompose()) == 1
    want = 2 / 3 * np.pi * (40**3 - 32**3)                    # 2 mm wall + 6 mm
    assert thick.volume() == pytest.approx(want, rel=0.06)
    with pytest.raises(ValueError):
        thicken.thicken(Manifold.cube((30, 30, 30)), 6)


def test_dome_parts_sit_on_flat_faces():
    # A little too wide: halves only fit upright on a curved edge, unless turned on the bed or cut again.
    dome = (Manifold.sphere(32.5, 64) - Manifold.sphere(24, 64)).trim_by_plane((0, 0, 1), 0).scale((1, 1.4, 1))
    parts, _, _ = plan.split(dome, SMALL, quiet)
    assert all(orient.poses(p, SMALL.limits)[0].contact > 100 for p in parts)


def test_wide_round_part_fits_at_an_angle():
    half_disc = Manifold.cylinder(20, 33, 33, 96).trim_by_plane((0, 1, 0), 0)    # 66 mm wide on a 60 mm bed
    pose = next(p for p in orient.poses(half_disc, SMALL.limits) if p.side == "-z")
    assert pose.spin and max(mesh.dims(orient.lay_down(half_disc, "-z", pose.spin))[:2]) <= 60
    assert not orient.poses(Manifold.cube((66, 66, 20)), SMALL.limits)


def test_chosen_cuts_keep_the_front_whole():
    orders = [plan.parse_cut("y=30"), plan.parse_cut("x@y>30")]
    parts, cuts, _ = plan.split(Manifold.cube((58, 80, 30)), SMALL, quiet, orders)
    assert len(parts) == 3
    front = [p for p in parts if mesh.bounds(p)[1][1] < 31]
    assert len(front) == 1 and mesh.dims(front[0])[0] == pytest.approx(58)
    with pytest.raises(ValueError):
        plan.parse_cut("front")


def test_table_prints_upside_down():
    assert orient.poses(table())[0].side == "+z"


@pytest.mark.parametrize("side", orient.TURNS)
def test_turns_put_the_named_side_down_without_mirroring(side):
    model = Manifold.cube((10, 20, 30)) + Manifold.cube((1, 1, 1)).translate((9.5, 19.5, 29.5))
    laid = orient.lay_down(model, side)
    assert np.linalg.det(orient.TURNS[side]) == pytest.approx(1)
    assert laid.bounding_box()[2] == pytest.approx(0)
    assert laid.volume() == pytest.approx(model.volume(), rel=1e-5)
    axis, sign = "xyz".index(side[1]), 1 if side[0] == "+" else -1
    assert orient.TURNS[side][2][axis] == -sign


def test_bending_strength_matches_the_textbook():
    assert plan.bending(CrossSection.square((40, 10)).translate((5, 7))) == pytest.approx(40 * 10**2 / 6, rel=1e-3)


@pytest.mark.parametrize("damage", ["hole", "inside_out"])
def test_damaged_mesh_is_repaired(tmp_path, damage):
    m = trimesh.creation.box((30, 40, 50)).subdivide()
    m = trimesh.Trimesh(m.vertices, m.faces[1:] if damage == "hole" else m.faces[:, ::-1], process=False)
    m.export(tmp_path / "bad.stl")
    solid, notes = mesh.load(tmp_path / "bad.stl")
    assert solid.volume() == pytest.approx(60000, rel=0.01)
    assert len(notes) > 1


def test_gcode_outside_the_bed_is_caught():
    stats = {"low": [-3, 5, 0.2], "high": [100, 100, 20]}
    assert gcode.problems(stats, (220, 220, 250), (100, 95, 20))


SQUARE = """;LAYER_COUNT:2
G92 E0
;LAYER:0
G0 F9000 X50 Y50 Z0.2
;TYPE:WALL-OUTER
G1 F1500 X60 Y50 E0.4
G1 X70 Y50 E0.8
G1 X70 Y70 E1.6
;TYPE:FILL
G1 X50 Y70 E2.4
;TIME_ELAPSED:10.0
;LAYER:1
G0 F9000 X50 Y50 Z0.4
;TYPE:WALL-OUTER
G1 F1500 X70 Y50 E3.2
;TIME_ELAPSED:14.5
G91
G1 Z10
"""


def points(folder, info, stream):
    import base64
    out = []
    for i, _ in enumerate(info[stream]):
        text = (folder / f"{info['name']}_{stream}{i}.js").read_text()
        out.append(np.frombuffer(base64.b64decode(text.split('"')[-2]), toolpath.POINT))
    return np.concatenate(out)


def test_playback_follows_the_gcode(tmp_path):
    (tmp_path / "s.gcode").write_text(SQUARE)
    info = toolpath.convert(tmp_path / "s.gcode", tmp_path)
    assert info["z"] == [0.2, 0.4] and info["start"] == [0, 10] and info["seconds"] == pytest.approx(14.5)
    p = points(tmp_path, info, "d")
    kind, xy = p["kind"] & 7, p["xyz"][:, :2] / 200 - 20
    # the point halfway along the first wall is dropped, the corners are kept
    assert [60, 50] not in xy.tolist() and [70, 70] in xy.tolist()
    assert set(kind) == {0, 1, 4}
    assert (np.diff(p["time"].astype(int)) >= 0).all() and p["time"][-1] == 14500
    wide = p["width"][kind == 1] / 100     # 0.04 mm filament per mm of line, 0.2 mm high
    assert wide == pytest.approx(0.04 * np.pi * 1.75**2 / 4 / 0.2, abs=0.02)
    assert not ((points(tmp_path, info, "s")["kind"] & 7) == 4).any()   # infill is not in the shell


def test_move_times_match_hand_calculation():
    # 100 mm at 50 mm/s, starting and stopping at 500 mm/s2: 2 s of travel plus 0.1 s for the ramps
    p = np.array([[0, 0, 0, 0, 50, 0], [100, 0, 0, 1, 50, 1]], float)
    assert toolpath.move_times(p, 500, 8).sum() == pytest.approx(2.1)


def has_cura():
    try:
        return bool(cura.Profile())
    except cura.CuraError:
        return False


@pytest.mark.skipif(not has_cura(), reason="needs Cura with a printer set up")
def test_model_to_gcode(tmp_path):
    model = Manifold.cube((70, 30, 24))
    mesh.save(model, tmp_path / "bar.stl")
    cli.main([str(tmp_path / "bar.stl"), "--size", "45x45x45", "--set", "adhesion_type=skirt"])
    out = tmp_path / "bar_print"
    data = json.loads((out / "plan.json").read_text())
    assert [p["name"] for p in data["parts"]] == ["part_01", "part_02", "dowels_01"]
    assert all(p["seconds"] > 60 and p["grams"] > 0.3 for p in data["parts"])
    first = (out / "gcode/part_01.gcode").read_text()
    assert "TIME:6666" not in first and "{material" not in first and "M109 S" in first
    assert 'href="watch.html"' in (out / "assembly.html").read_text(encoding="utf-8")
    index = json.loads((out / "watch_data/index.js").read_text().split("=", 1)[1])
    assert [p["name"] for p in index["parts"]] == ["part_01", "part_02", "dowels_01"]
    for shown, planned in zip(index["parts"], data["parts"]):
        assert shown["seconds"] == pytest.approx(planned["seconds"], rel=0.01)
    assert len(index["assembly"]["dowels"]) == data["steps"][0]["dowels"] > 0


def test_brim_advice_does_not_block_printing(tmp_path, capsys):
    mesh.save(Manifold.cube((8, 8, 60)), tmp_path / "post.stl")
    cli.main([str(tmp_path / "post.stl"), "--plan-only"])
    assert "Do not print" not in capsys.readouterr().out
