import http.client
import json
import shutil
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import trimesh

from stl_chunker import app, cura, mesh, source


@pytest.fixture
def site():
    """A small website. Its pages are {path: (status, headers, body)}."""
    pages = {}

    class Web(BaseHTTPRequestHandler):
        def do_GET(self):
            status, headers, body = pages.get(self.path, (404, {}, b""))
            self.send_response(status)
            for k, v in headers.items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass
    server = ThreadingHTTPServer(("127.0.0.1", 0), Web)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", pages
    server.shutdown()
    server.server_close()


def box(size=(60, 30, 20), kind="stl"):
    data = trimesh.creation.box(size).export(file_type=kind)
    return data.encode() if isinstance(data, str) else data


@pytest.mark.parametrize("kind", ["stl", "stl_ascii", "obj", "ply", "off", "glb", "3mf"])
def test_every_format_keeps_its_size(tmp_path, kind):
    path = tmp_path / f"box.{kind.split('_')[0]}"
    path.write_bytes(box(kind=kind))
    v, f = mesh.read(source.fetch(f'"{path}"', tmp_path))
    assert (v.max(0) - v.min(0)).tolist() == pytest.approx([60, 30, 20])
    assert len(f) == 12


def test_step_files_come_out_in_mm(tmp_path):
    path = tmp_path / "part.step"
    path.write_text(STEP)
    v, _ = mesh.read(source.fetch(path, tmp_path))
    assert (v.max(0) - v.min(0)).tolist() == pytest.approx([10, 10, 0], abs=1e-3)


def test_links_to_a_file(tmp_path, site):
    url, pages = site
    pages["/a%20b.stl?x=1"] = (200, {}, box())
    pages["/get/17"] = (200, {"Content-Disposition": 'attachment; filename="../../evil name.bin"'}, box())
    pages["/moved"] = (302, {"Location": "/a%20b.stl?x=1"}, b"")
    assert source.fetch(f"{url}/a b.stl?x=1", tmp_path).name == "a b.stl"
    odd = source.fetch(f"{url}/get/17", tmp_path)
    assert odd.name == "evil name.stl" and odd.parent == tmp_path
    assert source.fetch(f"{url}/moved", tmp_path).name == "a b-2.stl"
    assert not list(tmp_path.glob("*.part"))


def test_link_to_a_page(tmp_path, site):
    url, pages = site
    pages["/helmet.stl"] = (200, {}, box())
    pages["/one"] = (200, {}, b"<!doctype html><a href='helmet.stl'>get</a> <a href='all.zip'>zip</a>")
    pages["/two"] = (200, {}, b'<html><script>{"u":"http:\\/\\/x.test\\/a.stl","v":"/b.obj"}</script>')
    pages["/none"] = (200, {}, b"<html>sign in</html>")
    assert source.fetch(f"{url}/one", tmp_path).name == "helmet.stl"
    with pytest.raises(source.Choose) as many:
        source.fetch(f"{url}/two", tmp_path)
    assert many.value.options == [("a.stl", "http://x.test/a.stl"), ("b.obj", f"{url}/b.obj")]
    for bad in ("none", "missing"):
        with pytest.raises(source.SourceError):
            source.fetch(f"{url}/{bad}", tmp_path)


def test_share_links_point_to_the_file():
    assert source.direct("https://github.com/a/b/blob/main/x.stl") == "https://github.com/a/b/raw/main/x.stl"
    assert "id=AbC-1&" in source.direct("https://drive.google.com/file/d/AbC-1/view?usp=sharing")
    assert "dl=1" in source.direct("https://www.dropbox.com/s/k/x.stl?dl=0")


def test_zip_with_one_or_several_models(tmp_path):
    path = tmp_path / "set.zip"
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("readme.txt", "hi")
        z.writestr("../../out.stl", box())
    out = tmp_path / "out"
    assert source.fetch(path, out).parent == out
    with zipfile.ZipFile(path, "a") as z:
        z.writestr("more/b.stl", box())
    with pytest.raises(source.Choose) as many:
        source.fetch(path, out)
    assert source.fetch(many.value.options[1][1], out).name == "b.stl"


def test_unreadable_input_is_explained(tmp_path):
    (tmp_path / "x.pdf").write_bytes(b"%PDF")
    (tmp_path / "x.3mf").write_bytes(b"junk")
    for bad in ("", tmp_path / "gone.stl", tmp_path / "x.pdf"):
        with pytest.raises(source.SourceError):
            source.fetch(bad, tmp_path)
    with pytest.raises(mesh.MeshError):
        mesh.read(tmp_path / "x.3mf")


@pytest.fixture
def web(tmp_path):
    server = app.serve(tmp_path / "prints", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
        body = json.dumps(body).encode() if isinstance(body, dict) else body
        c.request(method, path, body, {"X-Stl-App": "1"} if headers is None else headers)
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, data

    def wait():
        for _ in range(1200):
            task = json.loads(call("GET", "/api/state")[1])["task"]
            if task["status"] != "running":
                return task
            time.sleep(0.1)
        raise AssertionError("the task never ended")
    yield call, wait, tmp_path
    server.shutdown()
    server.server_close()


def test_other_websites_are_refused(web):
    call, _, tmp = web
    (tmp / "secret.txt").write_text("x")
    assert call("POST", "/api/open", {"text": "x"}, {})[0] == 403
    assert call("GET", "/api/state", headers={"Host": "evil.test"})[0] == 403
    assert call("GET", "/api/state", headers={"Sec-Fetch-Site": "cross-site"})[0] == 403
    for path in ("/files/../secret.txt", "/files/..%2Fsecret.txt", "/files/C:/Windows/win.ini", "/files/"):
        assert call("GET", path)[0] == 404


def test_preview_of_a_large_model_is_thinned():
    ball = trimesh.creation.icosphere(6, 50)
    v, f = ball.vertices.astype("f4"), ball.faces.astype("u4")
    exact, light = mesh.outline(v, f), mesh.outline(v, f, most=10_000, cells=40)
    assert len(exact) == 3 * len(f) and len(light) < len(exact) / 4
    assert abs(((light - 50) ** 2).sum(1) ** 0.5 - 50).max() < 1


def test_wrong_file_gets_an_answer(web):
    call, _, tmp = web
    for _ in range(5):
        status, body = call("POST", "/api/upload?name=notes.txt", b"x" * 5_000_000)
        assert status == 400 and b"notes.txt" in body
    assert not list((tmp / "prints/models").iterdir())


def test_options_become_a_command():
    args = app.command("m.stl", "out", {"cuts": ["y=160", "x@y>160"], "plan_only": True,
                                        "settings": {"speed_print": "60"}})
    for wanted in ("--cut=x@y>160", "--set=speed_print=60", "--plan-only"):
        assert wanted in args
    for bad in ({"cuts": ["q"]}, {"size": [1, 2, 3]}, {"scale": 0}, {"settings": {"a b": "1"}}, {"thicken": "x"}):
        with pytest.raises(ValueError):
            app.command("m.stl", "out", bad)


@pytest.fixture
def copied_cura(tmp_path, monkeypatch):
    """A copy of the user's Cura files, so that no test can touch the real ones."""
    try:
        real = cura.Profile().user_dir
    except cura.CuraError as err:
        pytest.skip(str(err))
    copy = tmp_path / "cura" / real.name
    for sub in ("machine_instances", "extruders", "user", "quality_changes", "definition_changes", "materials",
                "variants", "quality", "intent", "definitions"):
        if (real / sub).exists():
            shutil.copytree(real / sub, copy / sub)
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr(cura, "cura_is_open", lambda: False)
    return copy


def test_settings_follow_a_change(copied_cura, web):
    call, _, _ = web

    def ask(changes):
        status, body = call("POST", "/api/settings", {"settings": changes})
        body = json.loads(body)
        return status, {r["key"]: r for r in body["rows"]} if status == 200 else body["error"]
    before, after = ask({})[1], ask({"speed_print": "80", "adhesion_type": "brim"})[1]
    assert len(before) > 300
    assert after["speed_print"]["value"] == 80 and after["speed_print"]["cura"] == before["speed_print"]["value"]
    assert after["speed_infill"]["value"] != before["speed_infill"]["value"]
    assert after["brim_width"]["used"] and not before["brim_width"]["used"] or before["adhesion_type"]["value"] == "brim"
    for bad in ({"speed_print": "-1"}, {"speed_print": "fast"}, {"wall_line_count": "2.5"}, {"nope": "1"},
                {"support_enable": "=1"}, {"adhesion_type": "glue"}, {"infill_angles": "[__import__('os')]"},
                {"machine_start_gcode": "{1}"}, {"layer_height": "nan"}):
        status, error = ask(bad)
        assert status == 400 and error, bad


def test_saving_to_cura_changes_only_what_was_asked(copied_cura, web, monkeypatch):
    call, _, tmp = web
    files = sorted((copied_cura / "user").glob("*.cfg"))
    old = {f: dict(cura._ini(f)["values"]) for f in files}
    text = {f.name: f.read_bytes() for f in files}
    change = {"infill_sparse_density": "17", "adhesion_type": "brim", "infill_angles": "45, 135"}
    monkeypatch.setattr(cura, "cura_is_open", lambda: True)
    assert call("POST", "/api/save-settings", {"settings": change})[0] == 400
    assert {f.name: f.read_bytes() for f in files} == text
    monkeypatch.setattr(cura, "cura_is_open", lambda: False)
    status, body = call("POST", "/api/save-settings", {"settings": change})
    assert status == 200, body
    now = {f: dict(cura._ini(f)["values"]) for f in files}
    moved = {k: v for f in files for k, v in now[f].items() if old[f].get(k) != v}
    assert moved.items() <= {"infill_sparse_density": "17", "adhesion_type": "brim", "infill_angles": "[45, 135]"}.items()
    assert all(old[f].keys() <= now[f].keys() for f in files)
    p = cura.Profile()
    assert (p.get("infill_sparse_density"), p.get("adhesion_type"), p.get("infill_angles")) == (17, "brim", [45, 135])
    backup = Path(json.loads(body)["backup"])
    assert all(f.read_bytes() == text[f.name] for f in backup.iterdir()) and len(list(backup.iterdir())) == 2


def test_upload_to_gcode(web, copied_cura):
    call, wait, tmp = web
    assert call("POST", "/api/upload?name=bar.stl", box((70, 30, 20)))[0] == 200
    assert wait()["result"]["triangles"] == 12
    assert len(call("GET", "/api/shape")[1]) == 12 * 36
    options = {"size": [45, 45, 45], "settings": {"adhesion_type": "skirt"}}
    assert call("POST", "/api/run", {**options, "plan_only": True})[0] == 200
    planned = wait()
    assert planned["status"] == "done", planned
    assert not planned["result"]["sliced"]
    call("POST", "/api/run", options)
    assert call("POST", "/api/run", options)[0] == 400   # one at a time
    first = wait()["result"]
    assert first["folder"] == "bar_print" and first["sliced"] and first["watch"]   # replaces the preview
    for name in ("assembly.html", "watch.html", "gcode/part_01.gcode"):
        assert call("GET", f"/files/bar_print/{name}")[0] == 200
    call("POST", "/api/run", options)
    time.sleep(1)
    call("POST", "/api/cancel", {})
    assert wait()["status"] == "cancelled"
    assert not list((tmp / "prints/bar-2_print").glob("gcode/*.gcode"))
    assert list((tmp / "prints/bar_print").glob("gcode/*.gcode"))   # sliced work is never written over


STEP = """ISO-10303-21;
HEADER;FILE_DESCRIPTION((''),'2;1');FILE_NAME('','',(''),(''),'','','');FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('x');
#2=PRODUCT_CONTEXT('',#1,'mechanical');
#3=PRODUCT('p','p','',(#2));
#4=PRODUCT_DEFINITION_FORMATION('','',#3);
#5=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');
#6=PRODUCT_DEFINITION('design','',#4,#5);
#7=PRODUCT_DEFINITION_SHAPE('','',#6);
#8=SHAPE_DEFINITION_REPRESENTATION(#7,#9);
#9=MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#14,#30),#10);
#10=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#50))GLOBAL_UNIT_ASSIGNED_CONTEXT((#11,#12,#13))REPRESENTATION_CONTEXT('',''));
#11=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#12=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#13=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#50=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-07),#11,'','');
#14=AXIS2_PLACEMENT_3D('',#15,#16,#17);
#15=CARTESIAN_POINT('',(0.,0.,0.));
#16=DIRECTION('',(0.,0.,1.));
#17=DIRECTION('',(1.,0.,0.));
#30=SHELL_BASED_SURFACE_MODEL('',(#31));
#31=OPEN_SHELL('',(#32));
#32=ADVANCED_FACE('',(#33),#49,.T.);
#33=FACE_BOUND('',#34,.T.);
#34=EDGE_LOOP('',(#35,#36,#37,#38));
#35=ORIENTED_EDGE('',*,*,#39,.T.);
#36=ORIENTED_EDGE('',*,*,#40,.T.);
#37=ORIENTED_EDGE('',*,*,#41,.T.);
#38=ORIENTED_EDGE('',*,*,#42,.T.);
#39=EDGE_CURVE('',#43,#44,#51,.T.);
#40=EDGE_CURVE('',#44,#45,#52,.T.);
#41=EDGE_CURVE('',#45,#46,#53,.T.);
#42=EDGE_CURVE('',#46,#43,#54,.T.);
#43=VERTEX_POINT('',#15);
#44=VERTEX_POINT('',#47);
#45=VERTEX_POINT('',#48);
#46=VERTEX_POINT('',#55);
#47=CARTESIAN_POINT('',(10.,0.,0.));
#48=CARTESIAN_POINT('',(10.,10.,0.));
#55=CARTESIAN_POINT('',(0.,10.,0.));
#49=PLANE('',#14);
#51=LINE('',#15,#56);
#52=LINE('',#47,#57);
#53=LINE('',#48,#58);
#54=LINE('',#55,#59);
#56=VECTOR('',#17,1.);
#57=VECTOR('',#60,1.);
#58=VECTOR('',#61,1.);
#59=VECTOR('',#62,1.);
#60=DIRECTION('',(0.,1.,0.));
#61=DIRECTION('',(-1.,0.,0.));
#62=DIRECTION('',(0.,-1.,0.));
ENDSEC;
END-ISO-10303-21;
"""
