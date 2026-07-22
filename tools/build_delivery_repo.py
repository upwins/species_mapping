#!/usr/bin/env python3
"""
build_delivery_repo.py  (species_mapping -> upwins-hsi-preprocessing)
=====================================================================

Assemble a clean, client-ready delivery copy of the hyperspectral preprocessing
project (empirical-line calibration -> reflectance -> training ROIs) from this
research repo. The research repo is left untouched.

Run:
    python tools/build_delivery_repo.py [--out /path/to/upwins-hsi-preprocessing]

Default output: ../upwins-hsi-preprocessing

Notes
-----
* utils.py and hsiViewer/ are placed at the delivery repo ROOT so the notebooks'
  bare imports (`import utils`, `from hsiViewer import ...`) work exactly as they
  do now, launched from the repo root. No package rewrite, no install step.
* Large data (imagery) is not copied. The small calibration set IS copied so the
  calibration + reflectance notebooks reproduce from a clone.
* Notebook outputs are stripped for a clean delivery.
"""
import argparse
import json
import shutil
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
DEFAULT_OUT = SRC.parent / "upwins-hsi-preprocessing"
REPORT = []


def note(m):
    print(m)
    REPORT.append(m)


# ---------------- notebook helpers ----------------
def load_nb(p):
    return json.load(open(p))


def save_nb(nb, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)
        f.write("\n")


def strip_outputs(nb):
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            c["outputs"] = []
            c["execution_count"] = None


def _src(c):
    return "".join(c["source"])


def set_src(c, text):
    c["source"] = text.splitlines(keepends=True)


def code_cell(nb, idx):
    return nb["cells"][idx]


def replace(c, old, new):
    s = _src(c)
    if old not in s:
        raise RuntimeError(f"pattern not found:\n{old}")
    set_src(c, s.replace(old, new))


def append_config_loader(nb):
    """Append a config.yaml loader to the imports cell (cell 0)."""
    c = nb["cells"][0]
    set_src(c, _src(c).rstrip() + "\n\n" + CONFIG_LOADER)


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": [text]}


def insert_narration(nb, narr):
    out = []
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "code" and i in narr:
            out.append(md(narr[i]))
        out.append(c)
    nb["cells"] = out


CONFIG_LOADER = """\
# --- Load configuration (paths + parameters live in config.yaml) ---
import yaml
with open('config.yaml') as _f:
    CONFIG = yaml.safe_load(_f)"""


# ---------------- per-notebook transforms ----------------
def build_nb1(out):
    nb = load_nb(SRC / "1. Create ROIs for the Low and Mid Cal Panels.ipynb")
    strip_outputs(nb)
    append_config_loader(nb)
    replace(code_cell(nb, 3),
            "dir = 'D:/Site Collections/Morven_20250708'\n"
            "fname = 'raw_0_or'\n"
            "fname_hdr = 'raw_0_or.hdr'",
            "dir = CONFIG['paths']['cal_image_dir']\n"
            "fname = CONFIG['paths']['cal_image']\n"
            "fname_hdr = CONFIG['paths']['cal_image'] + '.hdr'")
    replace(code_cell(nb, 4),
            "fname_sli = 'cal_tarp_spectra.sli'\n"
            "fname_sli_hdr = 'cal_tarp_spectra.hdr'",
            "fname_sli = CONFIG['paths']['cal_library_sli']\n"
            "fname_sli_hdr = CONFIG['paths']['cal_library_hdr']")
    replace(code_cell(nb, 8),
            "with open('CalPanels.pkl', 'rb') as f:",
            "with open(CONFIG['paths']['cal_panel_rois'], 'rb') as f:")
    replace(code_cell(nb, 12),
            "np.save('panel_low_spectra.npy', panel_low_spectra)\n"
            "np.save('panel_mid_spectra.npy', panel_mid_spectra)",
            "np.save(CONFIG['paths']['panel_low'], panel_low_spectra)\n"
            "np.save(CONFIG['paths']['panel_mid'], panel_mid_spectra)")
    replace(code_cell(nb, 19),
            "np.save('gain.npy', gain)\n"
            "np.save('offset.npy', offset)",
            "np.save(CONFIG['paths']['gain'], gain)\n"
            "np.save(CONFIG['paths']['offset'], offset)")
    insert_narration(nb, NARR1)
    save_nb(nb, out / "notebooks/01_calibrate_cal_panels.ipynb")
    note("  01_calibrate_cal_panels.ipynb")


def build_nb2(out):
    nb = load_nb(SRC / "2. Convert Images to Reflectance.ipynb")
    strip_outputs(nb)
    append_config_loader(nb)
    replace(code_cell(nb, 1),
            "gain = np.load('gain.npy')\n"
            "offset = np.load('offset.npy')",
            "gain = np.load(CONFIG['paths']['gain'])\n"
            "offset = np.load(CONFIG['paths']['offset'])")
    replace(code_cell(nb, 3),
            "smoothing_level = 2\n"
            "# wl range(s) to remove (in nanometers)\n"
            "bbl_wl_ranges = [[0,425], [750,770], [900,2500]]\n\n"
            "# data directory\n"
            "dir = 'D:/Site Collections/Morven_20250708'\n"
            "fname = 'raw_34850_or'\n"
            "fname_hdr = 'raw_34850_or.hdr'",
            "smoothing_level = CONFIG['reflectance']['smoothing_level']\n"
            "# wl range(s) to remove (in nanometers)\n"
            "bbl_wl_ranges = CONFIG['reflectance']['bbl_wl_ranges']\n\n"
            "# raw image to convert to reflectance\n"
            "dir = CONFIG['paths']['raw_image_dir']\n"
            "fname = CONFIG['paths']['raw_image']\n"
            "fname_hdr = CONFIG['paths']['raw_image'] + '.hdr'")
    replace(code_cell(nb, 5),
            "bbl_wl_ranges = [[0,425], [750,770], [900,2500]]",
            "bbl_wl_ranges = CONFIG['reflectance']['bbl_wl_ranges']")
    replace(code_cell(nb, 6),
            "dir = 'data/morven_4000'\n"
            "fname = 'raw_4000_or_ref.img'\n"
            "fname_hdr = 'raw_4000_or_ref.hdr'",
            "dir = CONFIG['paths']['reflectance_image_dir']\n"
            "fname = CONFIG['paths']['reflectance_image']\n"
            "fname_hdr = CONFIG['paths']['reflectance_image'].rsplit('.', 1)[0] + '.hdr'")
    insert_narration(nb, NARR2)
    save_nb(nb, out / "notebooks/02_convert_to_reflectance.ipynb")
    note("  02_convert_to_reflectance.ipynb")


def build_nb3(out):
    nb = load_nb(SRC / "3. Create ROIs for Model Training.ipynb")
    strip_outputs(nb)
    append_config_loader(nb)
    replace(code_cell(nb, 2),
            "dir = 'data/morven_4000'\n"
            "fname = 'raw_4000_or_ref.img'\n"
            "fname_hdr = 'raw_4000_or_ref.hdr'",
            "dir = CONFIG['paths']['reflectance_image_dir']\n"
            "fname = CONFIG['paths']['reflectance_image']\n"
            "fname_hdr = CONFIG['paths']['reflectance_image'].rsplit('.', 1)[0] + '.hdr'")
    insert_narration(nb, NARR3)
    save_nb(nb, out / "notebooks/03_create_training_rois.ipynb")
    note("  03_create_training_rois.ipynb")


def build_nb4_legacy(out):
    nb = load_nb(SRC / "4. Traing and Apply Model.ipynb")
    strip_outputs(nb)
    banner = md(
        "# ⚠️ Legacy — LDA classifier (superseded)\n\n"
        "This notebook trains and applies an older **Linear Discriminant Analysis** "
        "classifier. It is kept for reference only. The current, supported classifier "
        "is the multi-task CNN in the **`upwins-veg-classifier`** repo, which consumes "
        "the reflectance images and training ROIs produced by notebooks 01–03 here.\n\n"
        "Paths in this notebook are not wired to `config.yaml`; edit them directly if "
        "you want to run it.")
    nb["cells"].insert(0, banner)
    save_nb(nb, out / "notebooks/legacy/train_apply_lda_model.ipynb")
    note("  notebooks/legacy/train_apply_lda_model.ipynb (legacy banner added)")


# ---------------- narration ----------------
NARR1 = {
    0: "**Imports and setup** for the calibration workflow: `spectral`, scikit-learn, "
       "matplotlib, and the interactive **hsiViewer** ROI tools.",
    3: "**Open the cal-panel image.** Reads the raw image that contains the calibration "
       "tarps and its wavelengths. Set this image in `config.yaml`.",
    4: "**Load and resample the tarp library.** Loads the ASD cal-tarp reference spectra "
       "and resamples them to the image's bands, so measured and reference tarp spectra "
       "share one band axis.",
    7: "**Interactive.** Opens the hsiViewer ROI tool — draw regions of interest on the "
       "low and mid reflectance tarps and save them (loaded in the next cell).",
    8: "**Load the panel ROIs.** Reads the saved cal-panel ROIs and extracts the raw "
       "spectra for the low and mid panels.",
    9: "**Drop saturated pixels** (near the sensor's maximum) so they don't bias the "
       "calibration fit.",
    10: "**Average** the low and mid panel spectra to one mean spectrum each.",
    11: "**Plot** the raw and normalized panel spectra to visually confirm the ROIs are clean.",
    12: "**Save** the panel spectra for reference/reuse.",
    14: "**Gather ASD reference tarps.** Pulls the high / mid / dark tarp spectra out of "
        "the resampled library and averages each.",
    15: "**Plot** the ASD reference tarp spectra.",
    16: "**Single-band check.** Fits gain/offset for one band by regressing reference "
        "reflectance on measured counts.",
    17: "**Visualize** the linear fit for one band index — the relationship the "
        "empirical-line calibration relies on.",
    18: "**Fit every band.** Empirical-line calibration: regress reference reflectance on "
        "measured panel counts for all bands, then plot the resulting gain and offset curves.",
    19: "**Save the calibration.** Writes the per-band `gain` and `offset` that notebook 02 "
        "(and the batch script) apply to convert imagery to reflectance.",
}

NARR2 = {
    0: "**Imports and setup**, including `utils` (spatial smoothing) and the hsiViewer.",
    1: "**Load the calibration** (`gain`, `offset`) produced by notebook 01.",
    3: "**Open a raw image to convert**, and read the smoothing level and bad-band ranges "
       "from the config. Set the image in `config.yaml`.",
    5: "**Convert to reflectance.** Drops bad bands, applies per-band gain/offset, masks "
       "empty pixels, spatially smooths, and saves the reflectance image next to the raw one.",
    6: "**Optional — open a reflectance image** to inspect it.",
    7: "**Interactive.** Opens the reflectance image in the hsiViewer to examine pixels and spectra.",
}

NARR3 = {
    0: "**Imports and setup** for drawing training ROIs, including the interactive hsiViewer.",
    2: "**Open the reflectance image** you want to label. Set its path in `config.yaml`.",
    3: "**Interactive.** Opens the hsiViewer ROI tool. Draw labeled training ROIs, naming "
       "them with the **same convention as the ASD library** (e.g. `Ammo_bre_...`) so the "
       "classifier can read their labels. Save them — these `.pkl` files are the input to the "
       "`upwins-veg-classifier` training notebook.",
}


# ---------------- static scaffold ----------------
CONFIG_YAML = """\
# ==========================================================================
# Configuration for the UPWINS hyperspectral preprocessing project.
# Edit paths/parameters here rather than in the notebooks. Paths are relative
# to the repo root (launch Jupyter from the repo root). Point the *_image_dir
# entries at your real data for recording; a small calibration set ships under
# data/calibration/ so notebooks 02-03 reproduce from a clone.
# ==========================================================================

paths:
  # --- Notebook 01: calibration ---
  cal_image_dir: data/sample            # raw image containing the cal panels
  cal_image: raw_0_or                   # ENVI file name (no extension)
  cal_library_sli: data/calibration/cal_tarp_spectra.sli
  cal_library_hdr: data/calibration/cal_tarp_spectra.hdr
  cal_panel_rois: data/calibration/CalPanels.pkl     # saved cal-panel ROIs
  panel_low: data/calibration/panel_low_spectra.npy  # intermediate outputs
  panel_mid: data/calibration/panel_mid_spectra.npy

  # calibration coefficients (written by 01, read by 02 and the batch script)
  gain: data/calibration/gain.npy
  offset: data/calibration/offset.npy

  # --- Notebook 02: raw image to convert to reflectance ---
  raw_image_dir: data/sample
  raw_image: raw_34850_or               # ENVI file name (no extension)

  # --- Notebooks 02/03: reflectance image to view / draw training ROIs on ---
  reflectance_image_dir: data/sample
  reflectance_image: raw_4000_or_ref.img

reflectance:
  smoothing_level: 2                    # spatial-smoothing iterations
  bbl_wl_ranges: [[0, 425], [750, 770], [900, 2500]]   # bad-band wl ranges (nm) to drop

batch:
  # For scripts/batch_convert_reflectance.py: convert every image in this
  # directory whose file name ends with `ends_with`.
  input_dir: data/sample
  ends_with: _or
"""

REQUIREMENTS = """\
# Pinned for reproducibility. PyQt5 + pyqtgraph power the interactive hsiViewer
# used to draw ROIs (notebooks 01 and 03), so a display/desktop session is needed
# for those steps.
numpy==1.26.4
scipy==1.13.1
scikit-learn==1.5.1
pandas==2.2.2
spectral==0.23.1
matplotlib==3.9.2
psutil==6.0.0
PyYAML==6.0.2

# Interactive hyperspectral viewer (ROI drawing)
PyQt5==5.15.11
PyQt5-sip==12.15.0
pyqtgraph==0.13.7
"""

GITIGNORE = """\
# Large imagery lives outside the repo; keep only the small committed sample.
data/*
!data/calibration/
!data/sample/
!data/README.md
data/sample/*
!data/sample/README.md

__pycache__/
*.pyc
.ipynb_checkpoints/
.env
"""

README = """\
# UPWINS Hyperspectral Preprocessing

Turn raw hyperspectral imagery into labeled training data for the
`upwins-veg-classifier`. Three steps:

1. **Calibrate** — empirical-line calibration from in-scene tarps → per-band gain/offset.
2. **Convert to reflectance** — apply the calibration, drop bad bands, smooth, and save.
3. **Create training ROIs** — draw labeled regions on the reflectance image; these `.pkl`
   ROIs feed the classifier's training notebook.

This is the **first half** of the UPWINS pipeline; training and prediction live in the
companion `upwins-veg-classifier` repo.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # or use the devcontainer
pip install -r requirements.txt
jupyter lab                                            # launch from the repo root
```

> Notebooks 01 and 03 use the interactive **hsiViewer** (PyQt) to draw ROIs, so they
> need a desktop/display session. A small calibration set ships in `data/calibration/`
> so notebook 02 (and the non-interactive cells of 01) run from a fresh clone.

| Notebook | What it does |
|----------|--------------|
| `notebooks/01_calibrate_cal_panels.ipynb` | Draw ROIs on the cal tarps and fit per-band gain/offset. |
| `notebooks/02_convert_to_reflectance.ipynb` | Apply the calibration to a raw image → reflectance. |
| `notebooks/03_create_training_rois.ipynb` | Draw labeled training ROIs on a reflectance image. |
| `notebooks/legacy/train_apply_lda_model.ipynb` | Legacy LDA classifier (superseded by `upwins-veg-classifier`). |
| `scripts/batch_convert_reflectance.py` | Convert a whole directory of images to reflectance in one run. |

All paths and parameters are in `config.yaml`. For recording, point the `*_image_dir`
entries at your full data; see `data/README.md`. The recording guide is
`docs/recording_runbook.md`.

## Acknowledgment

This material is based upon work supported by the National Science Foundation
under Grant No. 2319470.
"""

CITATION = """\
cff-version: 1.2.0
title: UPWINS Hyperspectral Preprocessing
message: "If you use this software, please cite it as below."
type: software
authors:
  - name: UPWINS
license: MIT
abstract: >-
  Empirical-line calibration of hyperspectral imagery to reflectance and
  interactive ROI collection, producing training data for vegetation classification.
identifiers:
  - type: other
    value: "NSF Grant No. 2319470"
    description: Funding source
"""

DATA_README = """\
# Data

Large imagery is **not** committed. What ships:

```
data/
├── calibration/       Committed calibration set (small), so notebooks 02-03 reproduce:
│   ├── cal_tarp_spectra.sli / .hdr   ASD cal-tarp reference library
│   ├── CalPanels.pkl                 saved cal-panel ROIs (from the hsiViewer step in nb 01)
│   ├── panel_low_spectra.npy         intermediate panel spectra
│   ├── panel_mid_spectra.npy
│   ├── gain.npy / offset.npy         per-band calibration coefficients
└── sample/            Drop a small raw + reflectance example here for a runnable demo
```

## Full data

Point the `*_image_dir` entries in `config.yaml` at your real collection
directory for recording, or copy a raw cube + its reflectance product into
`data/sample/`. Raw ENVI cubes are large, so keep committed samples small.
"""

SAMPLE_README = """\
# Sample data placeholder

Drop a small example collection here so the notebooks run end to end:

- `raw_0_or` + `.hdr` — a raw cube containing the calibration panels (notebook 01)
- `raw_34850_or` + `.hdr` — a raw cube to convert to reflectance (notebook 02)
- a reflectance cube (e.g. `raw_4000_or_ref.img` + `.hdr`) to draw training ROIs on (notebook 03)

Or edit `config.yaml` to point at wherever you keep the full data.
"""

LICENSE = """\
MIT License

Copyright (c) 2025 upwins

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

BATCH_SCRIPT = '''\
#!/usr/bin/env python3
"""
batch_convert_reflectance.py
============================

Batch companion to notebook 02: convert every raw image in a directory to
reflectance using the gain/offset from notebook 01, then bad-band removal and
spatial smoothing. Reflectance images are written next to each input as
`<name>_ref.img/.hdr`.

Paths and parameters come from config.yaml (run from the repo root):
    python scripts/batch_convert_reflectance.py
"""
import os
import gc
import time
import numpy as np
import spectral
import yaml

import utils  # spatial_smoothing

# ---- Configuration ----
with open("config.yaml") as f:
    CONFIG = yaml.safe_load(f)

data_dir = CONFIG["batch"]["input_dir"]
ends_with_text = CONFIG["batch"]["ends_with"]
smoothing_level = CONFIG["reflectance"]["smoothing_level"]
bbl_wl_ranges = CONFIG["reflectance"]["bbl_wl_ranges"]

# Calibration coefficients from notebook 01 (loaded once, subset per image).
gain_full = np.load(CONFIG["paths"]["gain"])
offset_full = np.load(CONFIG["paths"]["offset"])

# ---- Collect the images to process ----
fnames = [os.path.join(data_dir, f) for f in os.listdir(data_dir)
          if f.endswith(ends_with_text)]
print(f"Found {len(fnames)} image(s) ending with '{ends_with_text}' in {data_dir}")

for count, file_name in enumerate(fnames, start=1):
    gc.collect()
    start_time = time.time()
    print(f"\\nProcessing image {count} of {len(fnames)}: {file_name}")

    fname_hdr = file_name + ".hdr"
    im = spectral.envi.open(fname_hdr, file_name)
    wl = np.asarray(im.bands.centers)

    # Good-band indices (outside the bad-band ranges)
    indices = []
    for i in range(len(wl)):
        if not any(lo < wl[i] < hi for lo, hi in bbl_wl_ranges):
            indices.append(int(i))
    indices = np.asarray(indices, dtype=np.int16)

    nr, nc, nb = im.nrows, im.ncols, len(indices)
    gain = gain_full[indices]
    offset = offset_full[indices]
    wl_good = wl[indices]

    imRef = np.zeros((nr, nc, nb), dtype=np.float32)
    mask = (im.read_band(0) > 0).astype(np.float32)

    print("Converting to reflectance.")
    for i, b in enumerate(indices):
        imRef[:, :, i] = (gain[i] * np.squeeze(im.read_band(b) + offset[i]) * mask).astype(np.float32)

    for i in range(smoothing_level):
        print(f"Smoothing, iteration {i + 1}.")
        imRef = utils.spatial_smoothing(imRef, mask=mask).astype(np.float32)

    md = im.metadata
    md["wavelength"] = [str(w) for w in wl_good]
    out_hdr = file_name + "_ref.hdr"
    print(f"Saving {out_hdr}")
    spectral.envi.save_image(out_hdr, imRef, metadata=md, force=True)
    print(f"Done in {time.time() - start_time:.1f}s")
'''


def write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


def build(out: Path):
    if out.exists():
        note(f"Removing existing {out}")
        shutil.rmtree(out)
    note(f"Building delivery repo at: {out}\n")

    for d in ["notebooks/legacy", "hsiViewer", "scripts",
              "data/calibration", "data/sample", "docs"]:
        (out / d).mkdir(parents=True, exist_ok=True)

    note("Transforming notebooks:")
    build_nb1(out)
    build_nb2(out)
    build_nb3(out)
    build_nb4_legacy(out)

    note("\nSupport code (repo root, imported directly by the notebooks):")
    shutil.copy(SRC / "utils.py", out / "utils.py")
    note("  utils.py")
    for f in (SRC / "hsiViewer").glob("*.py"):
        shutil.copy(f, out / "hsiViewer" / f.name)
    note("  hsiViewer/ (%d files)" % len(list((out / 'hsiViewer').glob('*.py'))))

    note("\nCleaned batch script:")
    write(out / "scripts" / "batch_convert_reflectance.py", BATCH_SCRIPT)
    note("  scripts/batch_convert_reflectance.py (was atmospheric_compensation.py)")

    note("\nCalibration data (committed so nb 02-03 reproduce):")
    cal = {
        "cal_tarp_spectra.sli": "cal_tarp_spectra.sli",
        "cal_tarp_spectra.hdr": "cal_tarp_spectra.hdr",
        "CalPanels.pkl": "CalPanels.pkl",
        "panel_low_spectra.npy": "panel_low_spectra.npy",
        "panel_mid_spectra.npy": "panel_mid_spectra.npy",
        "gain.npy": "gain.npy",
        "offset.npy": "offset.npy",
    }
    for src_name, dst_name in cal.items():
        shutil.copy(SRC / src_name, out / "data" / "calibration" / dst_name)
        note(f"  data/calibration/{dst_name}")

    note("\nScaffold:")
    scaffold = {
        "config.yaml": CONFIG_YAML,
        "requirements.txt": REQUIREMENTS,
        ".gitignore": GITIGNORE,
        "README.md": README,
        "CITATION.cff": CITATION,
        "LICENSE": LICENSE,
        "data/README.md": DATA_README,
        "data/sample/README.md": SAMPLE_README,
    }
    for rel, text in scaffold.items():
        write(out / rel, text)
        note(f"  {rel}")

    for f in (SRC / ".devcontainer").glob("*"):
        (out / ".devcontainer").mkdir(exist_ok=True)
        shutil.copy(f, out / ".devcontainer" / f.name)
    note("  .devcontainer/ (copied)")

    write(out / "BUILD_REPORT.md",
          "# Build report\n\n" + "\n".join(f"- {l}" for l in REPORT) + "\n")
    note("\nDone.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    build(ap.parse_args().out.resolve())


if __name__ == "__main__":
    main()
