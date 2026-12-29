# stl-chunker

Cuts an STL that is too big for the printer into parts that fit, adds dowel joints, and slices
everything with your own UltiMaker Cura printer setup. The default part size is 200 x 200 x 230 mm,
for a Creality Ender 3 Pro.

![A 261 mm wide planter with a chosen cut through the middle](docs/model.png)

| The parts, with times and filament | The nozzle playback |
|---|---|
| ![Five parts pulled apart, showing the dowel holes](docs/parts.png) | ![Part 1 half printed, coloured by line type](docs/watch.png) |

```
stl-chunker model.stl --plan-only     # look at the cuts first
stl-chunker model.stl                 # then produce the G-code
```

The results go to `model_print/`:

| File | What it is |
|---|---|
| `assembly.html` | Exploded 3D view, print list, joining order |
| `watch.html` | Plays every print back in 3D, then shows the parts joining |
| `gcode/*.gcode` | Ready for the SD card |
| `stl/*.stl` | The same parts, already turned the right way up, to open in Cura |
| `plan.json` | Every cut with its scores |

## Use it in the browser

Double-click `Start stl-app.bat` (or run `stl-app`). The page runs on your computer only.

1. **Open a model.** Drop a file on the page, browse for one, or paste a link or a file path.
2. **Check the size.** Change the unit if the file is not in mm, and add your own cuts if you want them.
3. **Preview the cuts**, which skips slicing, or **Make G-code**.

It reads STL, 3MF, OBJ, STEP, PLY, OFF, GLB and ZIP. If a ZIP or a web page holds several models, it
asks which one you want. Results go to `prints/`, and sliced results are never written over.

### Cura settings

![Cura's settings in the page](docs/settings.png)

The **Cura settings** tab lists Cura's print settings with your profile's values, in Cura's order. You can search
them, or show the Basic, Advanced or Expert set. Settings that depend on a changed one follow it, and
values outside Cura's limits are refused.

- Changes apply to what you slice from the page. Your Cura profile stays as it is.
- **Save to Cura** writes them into your Cura profile. Close Cura first. The old files are copied to
  `prints/cura-backups/`; to go back, copy them into `%APPDATA%\cura\<version>\user`.
- Machine settings, start and end G-code, and dual extrusion can only be changed in Cura.

### Links

Links work when they lead to the file itself, or to a page with a direct link to it. GitHub, Google
Drive and Dropbox share links are turned into file links. Sites that need a sign-in or a button press,
such as Thingiverse, do not work: download there, then drop the file on the page.

The command line takes the same links, paths and formats: `stl-chunker https://example.com/model.stl`.

## Setup (Windows)

Needs Python 3.10 or newer, and UltiMaker Cura with your printer added.

```
python -m venv .venv
.venv\Scripts\pip install -e .[test]
.venv\Scripts\stl-chunker model.stl
```

## How it works

1. **Load and repair.** Closes holes and turns inside-out surfaces the right way (`mesh.py`).
2. **Choose cuts.** Halves the model until every part fits. Each cut is the best-scoring of up to about 100 positions (`plan.py`).
3. **Join.** Drills matching dowel holes, and checks that each one is surrounded by solid material (`joints.py`).
4. **Turn.** Picks the side that goes on the bed (`orient.py`).
5. **Slice.** Reads your printer, material, quality and custom settings from Cura and runs its engine (`cura.py`).
6. **Check.** Reads the G-code back and confirms that it stays on the bed and matches the part (`gcode.py`).

### What a cut is scored on

| Score | Weight | Question |
|---|---|---|
| `thin` | 3 | Does it pass through thin walls, or leave a thin skin behind the face? |
| `joint` | 3 | Is there room for dowels? |
| `stress` | 2 | How hard does the weight of the part bend the glued face? |
| `support` | 2 | How well do both halves print: supports, bed grip, layer direction? |
| `pieces` | 1 | Does it create extra parts? |
| `seam` | 1 | Does it nearly meet an earlier cut, leaving a strip too narrow to join? |
| `balance` | 0.3 | Are the halves similar in size? |

The weights are in `Config` in `plan.py`.

Because the model is only ever halved, it always goes back together: undo the cuts in reverse, and
each step closes along one straight line.

## Options

| Option | Use |
|---|---|
| `--size 200x200x230` | Largest part allowed, in mm |
| `--scale 25.4` | Resize first (this value converts inches) |
| `--cut y=160` | Choose a cut yourself. `x` finds the best spot near the middle; `x@y>160` cuts only the piece beyond y=160. Repeat for more. More cuts are added only if something still does not fit |
| `--thicken 9` | Adds wall on the inside of a thin open shell (helmet, mask), so dowels fit. The outside stays the same |
| `--clearance 0.2` | Gap around each dowel, per side. Raise it if dowels are too tight |
| `--set support_structure=tree` | Tree supports. On a hollow helmet they saved 24% of the time and 30% of the filament |
| `--set adhesion_type=brim` | Override any Cura setting. Can be repeated |
| `--no-watch` | Skip the 3D playback page. It takes about half the space of the G-code |
| `--jobs 2` | Parts sliced at once. More needs more memory |
| `--detail 0.05` | Mesh simplification in mm. 0 turns it off |

## Watch it print

`watch.html` opens by double-click and works offline, as long as `watch_data/` stays next to it.
It shows the nozzle laying each line, at 1x to 20,000x speed. Drag to turn, scroll to zoom, and hold
shift while dragging to move. **Moving bed** slides the bed as the real printer does, up to 60x.

To watch any other Cura G-code:

```
stl-watch file.gcode
```

How it works: `toolpath.py` turns the G-code into small files that the page (`watch.html`, plain
WebGL 2) loads as it needs them. The current stretch shows every move. Finished layers below it show
only the outside, so large prints stay smooth. Move times come from the printer's acceleration and
are scaled to match Cura's own time for each layer.

It shows the planned path, not physics: it cannot predict warping, stringing or a part coming loose.

## Limits

- Cuts are flat and follow the x, y and z directions. Turn the model first if it lies at an angle.
- The stress score covers the weight of the parts only, not loads on the finished object.
- Cura plugins (such as gradual flow) and post-processing scripts only run inside the Cura window.
  To use them, open the files from `stl/` in Cura.

## Tests

`pytest`. Tests that need Cura are skipped when it is not installed. Those that change settings work on a copy.

## Licence

[GNU AGPL v3](LICENSE), because the mesh repair uses `pymeshfix`, which has the same licence.
