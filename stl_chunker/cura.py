"""Slice with the CuraEngine inside an installed UltiMaker Cura, using the user's own printer setup.

CuraEngine on its own only knows default values: the Cura window normally works out the
hundreds of settings that depend on each other. This module does that step, reading the same
files Cura does (printer, extruder, material, quality profile and the user's overrides).
"""
import ast
import builtins
import configparser
import json
import math
import os
import re
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import quote_plus

MATERIAL_KEYS = {  # names used in Cura's material files -> setting names
    "print temperature": "default_material_print_temperature",
    "heated bed temperature": "default_material_bed_temperature",
    "standby temperature": "material_standby_temperature",
    "print cooling": "cool_fan_speed",
    "retraction amount": "retraction_amount",
    "retraction speed": "retraction_speed",
    "adhesion tendency": "material_adhesion_tendency",
    "surface energy": "material_surface_energy",
    "build volume temperature": "build_volume_temperature",
}


EDITABLE = ("float", "int", "bool", "enum", "[int]")
HIDDEN = ("machine_settings", "dual", "ppr", "command_line_settings")   # not print settings for one extruder


class CuraError(RuntimeError):
    pass


def _version(path):
    return tuple(int(n) for n in re.findall(r"\d+", path.name))


def find_install():
    roots = [Path(os.environ.get(v, "C:/none")) for v in ("ProgramFiles", "LOCALAPPDATA")]
    found = [p for r in roots for p in r.glob("*Cura*") if (p / "CuraEngine.exe").exists()]
    if not found:
        raise CuraError("UltiMaker Cura was not found. Install it, or pass --cura <folder>.")
    return max(found, key=_version)


def cura_is_open():
    if os.name != "nt":
        return False
    run = subprocess.run(["tasklist", "/FO", "CSV", "/NH"], capture_output=True, text=True, errors="replace")
    return any(line.lower().startswith(('"ultimaker-cura', '"cura.exe')) for line in run.stdout.splitlines())


def _ini(path):
    cfg = configparser.ConfigParser(interpolation=None)
    cfg.optionxform = str
    cfg.read(path, encoding="utf-8")
    return cfg


class Profile:
    """Every setting of one Cura printer, resolved to a final value."""

    def __init__(self, install=None, printer=None, overrides=None):
        self.install = Path(install) if install else find_install()
        self.resources = self.install / "share/cura/resources"
        version = ".".join(map(str, _version(self.install)[:2]))
        self.user_dir = Path(os.environ.get("APPDATA", "")) / "cura" / version
        self.overrides = {k: str(v) for k, v in (overrides or {}).items()}
        self._cache, self._busy = {}, set()

        machines = {}
        for f in sorted((self.user_dir / "machine_instances").glob("*.global.cfg")):
            cfg = _ini(f)
            machines[cfg["general"]["id"]] = cfg
        if not machines:
            raise CuraError(f"No printer is set up in Cura {version}. Open Cura once and add the Ender 3 Pro.")
        self.printers = list(machines)
        self.printer = printer or next(iter(machines))
        if self.printer not in machines:
            raise CuraError(f"Cura has no printer called {self.printer!r}. It has: {', '.join(machines)}")
        glob = [v for _, v in sorted(machines[self.printer]["containers"].items(), key=lambda kv: int(kv[0]))]

        self.defs, self.tree, self.groups = {}, [], {}
        self._load_definition(glob[-1], "definitions")
        extruder = []
        for f in sorted((self.user_dir / "extruders").glob("*.extruder.cfg")):
            cfg = _ini(f)
            if cfg["metadata"]["machine"] == self.printer and cfg["metadata"]["position"] == "0":
                extruder = [v for _, v in sorted(cfg["containers"].items(), key=lambda kv: int(kv[0]))]
        if not extruder:
            raise CuraError(f"Cura's extruder settings for {self.printer!r} were not found.")
        self._load_definition(extruder[-1], "extruders")
        self.user_files = {True: extruder[0], False: glob[0]}   # by "settable per extruder"
        self.names = {"quality": extruder[3], "material": extruder[4], "nozzle": extruder[5]}
        self.extruder = [self._container(c) for c in extruder[:-1]]
        self.globals = [self._container(c) for c in glob[:-1]]

    # --- reading Cura's files -------------------------------------------------
    def _load_definition(self, name, folder):
        for base in (self.user_dir / folder, self.resources / folder,
                     self.user_dir / "definitions", self.resources / "definitions"):
            path = base / f"{name}.def.json"
            if path.exists():
                break
        else:
            raise CuraError(f"Cura definition {name!r} is missing.")
        data = json.loads(path.read_text(encoding="utf-8"))
        if "inherits" in data:
            self._load_definition(data["inherits"], folder)

        def walk(settings, group=None, depth=0):
            for key, item in settings.items():
                props = {k: v for k, v in item.items() if k != "children"}
                if props.get("type") == "category":
                    self.groups[key] = props["label"]
                    walk(item.get("children", {}), key)
                    continue
                if key not in self.defs:
                    self.tree.append((key, group, depth))
                self._define(key, props)
                walk(item.get("children", {}), group, depth + 1)
        walk(data.get("settings", {}))
        for key, props in data.get("overrides", {}).items():
            self._define(key, props)

    def _define(self, key, props):
        entry = self.defs.setdefault(key, {})
        # A new default_value replaces an inherited formula, as it does in Cura, only if a value is given too.
        entry.update(props)

    def _container(self, name):
        if name.startswith("empty_"):
            return {}
        filename = quote_plus(name) + ".inst.cfg"
        for root in (self.user_dir, self.resources):
            for sub in ("user", "quality_changes", "definition_changes", "intent", "quality", "variants"):
                hit = next((root / sub).rglob(filename), None) if (root / sub).exists() else None
                if hit:
                    cfg = _ini(hit)
                    return dict(cfg["values"]) if cfg.has_section("values") else {}
        for root in (self.user_dir / "materials", self.resources / "materials"):
            stems = {f.name.split(".xml")[0]: f for f in root.glob("*.xml.fdm_material")} if root.exists() else {}
            hits = [s for s in stems if name == s or name.startswith(s + "_")]
            if hits:
                return self._material(stems[max(hits, key=len)])
        raise CuraError(f"Cura profile {name!r} is missing.")

    @staticmethod
    def _material(path):
        out = {}
        root = ET.parse(path).getroot()
        ns = {"m": root.tag[1:].split("}")[0]}
        diameter = root.find("m:properties/m:diameter", ns)
        if diameter is not None:
            out["material_diameter"] = "1.75" if float(diameter.text) < 2 else diameter.text
        for node in root.findall("m:settings/*", ns):
            key = node.get("key")
            if node.tag.endswith("setting") and node.text:
                if "/cura" in node.tag:
                    out[key] = node.text
                elif key in MATERIAL_KEYS:
                    out[MATERIAL_KEYS[key]] = node.text
        return out

    # --- working out values ---------------------------------------------------
    def get(self, key):
        if key not in self._cache:
            if key not in self.defs:
                raise KeyError(key)
            if key in self._busy:  # circular formula: fall back to the default, as the engine would
                return self._convert(key, self.defs[key].get("default_value"))
            self._busy.add(key)
            try:
                self._cache[key] = self._lookup(key)
            finally:
                self._busy.discard(key)
        return self._cache[key]

    def _lookup(self, key):
        d = self.defs[key]
        per_extruder = d.get("settable_per_extruder", True)
        order = self.extruder + self.globals if per_extruder else self.globals + self.extruder
        for container in [self.overrides, *order]:
            if key in container:
                raw = container[key]
                return self._convert(key, self._eval(raw[1:]) if raw.startswith("=") else raw)
        if "value" in d:
            value = d["value"]
            return self._convert(key, self._eval(value) if isinstance(value, str) else value)
        return self._convert(key, d.get("default_value"))

    def _eval(self, expr):
        tree = ast.parse(expr.strip(), mode="eval")
        same = lambda nr, key, *_: self.get(key)
        env = {
            "math": math,
            "extruderValue": same,
            "extruderValueFromContainer": same,
            "extruderValues": lambda key: [self.get(key)],
            "resolveOrValue": self.get,
            "valueFromContainer": lambda key, *_: self.get(key),
            "defaultExtruderPosition": lambda: "0",
            "anyExtruderNrWithOrDefault": lambda *_: "0",
            "anyExtruderWithMaterial": lambda *_: "0",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id not in env and node.id in self.defs:
                env[node.id] = self.get(node.id)
            elif isinstance(node, ast.Name) and node.id not in env and not hasattr(builtins, node.id):
                pass  # a loop variable inside the formula
        return eval(compile(tree, "<cura>", "eval"), env)

    def _convert(self, key, value):
        kind = self.defs[key].get("type")
        if not isinstance(value, str):
            return value
        if kind == "bool":
            return value.strip().lower() in ("true", "1", "yes")
        if kind in ("float", "int"):
            return float(value) if kind == "float" else int(float(value))
        if kind in ("[int]", "polygon", "polygons"):
            return ast.literal_eval(value) if value.strip() else []
        return value

    def expand(self, gcode):
        """Fill in {setting} placeholders in start and end G-code."""
        def fill(match):
            value = self._eval(match[1])
            return f"{value:g}" if isinstance(value, float) else str(value)
        return re.sub(r"\{([^{}\n]+)\}", fill, gcode)

    def resolved(self):
        out = {}
        for key in self.defs:
            value = self.get(key)
            if key in ("machine_start_gcode", "machine_end_gcode"):
                value = self.expand(value)
            if value is None:
                continue
            if isinstance(value, bool):
                value = str(value).lower()
            elif isinstance(value, (list, tuple)):
                value = json.dumps(value)
            out[key] = str(value)
        return out

    # --- changing settings ------------------------------------------------------
    def _limit(self, key, name, default=None):
        value = self.defs[key].get(name, default)
        try:
            return self._eval(value) if isinstance(value, str) else value
        except Exception:   # a few formulas need parts of Cura that are not here
            return default

    def check(self):
        """Test every override against Cura's own type and limits, and tidy its text. Raises ValueError."""
        for key, text in self.overrides.items():
            d = self.defs.get(key)
            if not d:
                raise ValueError(f"Cura has no setting called {key}")
            kind, name, text = d.get("type"), d.get("label", key), text.strip()
            if kind == "bool":
                if text.lower() not in ("true", "false"):
                    raise ValueError(f"{name} must be true or false")
                text = text.capitalize()
            elif kind in ("float", "int"):
                try:
                    number = float(text)
                except ValueError:
                    raise ValueError(f"{name} must be a number") from None
                if not math.isfinite(number) or kind == "int" and number != int(number):
                    raise ValueError(f"{name} must be a {'whole ' if kind == 'int' else ''}number")
                text = str(int(number)) if number == int(number) else str(number)
            elif kind == "enum":
                if text not in d["options"]:
                    raise ValueError(f"{name} must be one of: {', '.join(d['options'])}")
            elif kind == "[int]":
                if not re.fullmatch(r"\[?\s*(-?\d+\s*(,\s*-?\d+\s*)*)?\]?", text):
                    raise ValueError(f"{name} must be whole numbers with commas between them, such as 45, 135")
                text = f"[{text.strip('[] ')}]"
            else:
                raise ValueError(f"{name} can only be changed in Cura")
            self.overrides[key] = text
        for key in self.overrides:   # limits may depend on the other changes
            d, value = self.defs[key], self.get(key)
            if d["type"] in ("float", "int"):
                low, high = self._limit(key, "minimum_value"), self._limit(key, "maximum_value")
                unit = " " + d["unit"] if d.get("unit") else ""
                if isinstance(low, (int, float)) and value < low - 1e-9:
                    raise ValueError(f"{d['label']} must be at least {low:g}{unit}")
                if isinstance(high, (int, float)) and value > high + 1e-9:
                    raise ValueError(f"{d['label']} must be at most {high:g}{unit}")

    def listing(self):
        """The print settings in Cura's order, with their values now."""
        levels = {}
        for level in ("expert", "advanced", "basic"):
            path = self.resources / "setting_visibility" / f"{level}.cfg"
            if path.exists():
                cfg = configparser.ConfigParser(interpolation=None, allow_no_value=True)
                cfg.read(path, encoding="utf-8")
                levels.update({key: level for s in cfg.sections() for key in cfg[s]})
        out = []
        for key, group, depth in self.tree:
            d = self.defs[key]
            if group in HIDDEN or d["type"] not in EDITABLE:
                continue
            row = {"key": key, "group": self.groups[group], "depth": depth, "label": d["label"], "type": d["type"],
                   "about": d.get("description", ""), "unit": d.get("unit", ""), "level": levels.get(key, "all"),
                   "value": self.get(key), "used": bool(self._limit(key, "enabled", True))}
            if d["type"] == "enum":
                row["options"] = d["options"]
            if d["type"] in ("float", "int"):
                low, high = self._limit(key, "minimum_value_warning"), self._limit(key, "maximum_value_warning")
                row["unusual"] = (isinstance(low, (int, float)) and row["value"] < low - 1e-9
                                  or isinstance(high, (int, float)) and row["value"] > high + 1e-9)
            out.append(row)
        return out

    def save(self, backups):
        """Write the overrides into Cura's own files, as if they had been typed there. Returns the backup folder."""
        self.check()
        if not self.overrides:
            raise ValueError("Nothing has been changed")
        if cura_is_open():
            raise ValueError("Close Cura first. While it is open it would write its old settings back.")
        jobs = {}
        for key, value in self.overrides.items():
            name = self.user_files[bool(self.defs[key].get("settable_per_extruder", True))]
            path = self.user_dir / "user" / (quote_plus(name) + ".inst.cfg")
            if not path.exists():
                raise CuraError(f"Cura's file {path.name} is missing. Open Cura once, close it, and try again.")
            jobs.setdefault(path, {})[key] = value
        folder = Path(backups) / time.strftime("%Y-%m-%d_%H-%M-%S")
        folder.mkdir(parents=True, exist_ok=True)
        for path in jobs:
            shutil.copy2(path, folder / path.name)
        try:
            for path, values in jobs.items():
                cfg = _ini(path)
                if not cfg.has_section("values"):
                    cfg.add_section("values")
                for key, value in values.items():
                    cfg["values"][key] = value
                fresh = path.with_name(path.name + ".new")
                with open(fresh, "w", encoding="utf-8") as f:
                    cfg.write(f)
                os.replace(fresh, path)
        except OSError:
            for path in jobs:
                shutil.copy2(folder / path.name, path)
            raise
        return folder

    # --- slicing ----------------------------------------------------------------
    def slice(self, stl, gcode, threads=4):
        """Slice one STL that is centred on x=y=0 and stands on z=0. Returns time, filament and extents."""
        stl, gcode = Path(stl).resolve(), Path(gcode).resolve()
        settings = self.resolved()
        # The Cura window normally writes the heating commands when the start G-code lacks them.
        start = self.get("machine_start_gcode")
        settings["material_bed_temp_prepend"] = str("material_bed_temperature" not in start).lower()
        settings["material_print_temp_prepend"] = str("material_print_temperature" not in start).lower()
        job = gcode.with_suffix(".settings.json")
        job.write_text(json.dumps({"global": settings, "extruder.0": settings,
                                   f"{stl.name}": {"extruder_nr": "0"}, "limit_to_extruder": {}}))
        cmd = [str(self.install / "CuraEngine.exe"), "slice", "-v", f"-m{threads}",
               "-d", f"{self.resources / 'definitions'};{self.resources / 'extruders'}",
               "-r", str(job), "-o", str(gcode)]
        try:
            run = subprocess.run(cmd, cwd=stl.parent, capture_output=True, text=True, errors="replace")
        finally:
            job.unlink(missing_ok=True)
        if run.returncode or not gcode.exists() or gcode.stat().st_size < 1000:
            raise CuraError(f"CuraEngine failed on {stl.name}:\n" + (run.stderr or run.stdout)[-1500:])
        return run
