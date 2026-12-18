# LATE: Local Atomic Topology Extractor

A simple tool to extract local atomic environments from crystal structures using VESTA and Python.

## Overview

This tool helps you analyse the local environment around specific atoms in crystal structures. It takes a crystal structure, finds a central atom of your choice, and extracts all atoms within a specified radius while preserving the original bonding information.

![LATE showing the two Ba sites in the example structure](docs/screenshot.png)

## Quick Start Guide

### Step 1: Prepare Your Crystal Structure in VESTA

1. **Import your crystal structure** into VESTA (any supported format: CIF, POSCAR, etc.)

2. **Create a supercell** large enough for your analysis:
   - Go to `Objects` → `Boundary` → `x(max) = N, y(max) = N, ...`
   - Increase the supercell dimensions (e.g., 3×3×3 or 5×5×5)
   - **Important**: Make sure the supercell is large enough.

3. **Export as XYZ file**:
   - Go to `File` → `Export Data`
   - Choose XYZ format
   - **Critical**: When asked "Do you want to save hidden atoms?", click **"No"**
   - Save the file

### Step 2: Find the Local Environments with LATE

Start the program from source (see [Running from source](#running-from-source)), or [build `LATE.exe`](#building-lateexe) and double-click it. The included `test.xyz` is an example to try.

1. **Open XYZ file**: choose the `.xyz` file exported from VESTA. LATE shows which elements it contains.
2. **Central element**: pick it from the list, type it, or use the periodic table.
3. **Radius (Å)**: `3.5` and `3,5` both work.
   - 2-4 Å: first coordination shell
   - 4-6 Å: first and second shells
   - 6-10 Å: extended environment
4. **Find environments**: LATE lists every distinct local environment (site) of that element.
   - **Sites**: site 1 is the one closest to the crystal centre. Click a site to view it.
   - **Shells**: neighbours grouped by element and distance. Click a shell to mark it in the 3D view.
   - **3D view**: drag to rotate, scroll to zoom, double-click to reset.
5. **Save**: one site, all sites, or a CSV table with all neighbour distances.

#### Output files

Files are saved in a folder named `output` next to your XYZ file, for example `supercell_filtered_Ba_5.0A_site1.xyz`. The central atom comes first, at (0, 0, 0). Saving again with the same settings replaces the earlier file.

#### How sites are compared

Two atoms have the same environment if all distances to their neighbours agree within 0.01 Å, and the distances among the nearest neighbours (about 40) agree within 0.02 Å. The second check separates sites with equal distances but different angles, such as cubic and hexagonal stacking. Mirror images count as the same.

Atoms too close to the edge of the supercell are left out, because missing neighbours would make them look like different sites.

#### Troubleshooting

- **"Incomplete environment"**: the sphere does not fit in the supercell, so neighbours are missing. Use a larger supercell or a smaller radius.
- **"Near the edge of the supercell"**: the sphere fits but reaches the outer layer, which VESTA may have filled only partly. Extra sites can appear. A larger supercell removes the doubt.
- **"This is not an XYZ file"**: export the structure from VESTA again as XYZ.

### Step 3: Visualise the Result in VESTA

1. **Import the filtered structure**: Open the saved file in VESTA.

2. **View the local environment**: You will see:
   - The central atom of your chosen element
   - All neighbouring atoms within the specified radius
   - **Original bond distances and angles preserved**

## Running from source

Requires Python 3.9 or newer. Download the code with `Code` → `Download ZIP` on GitHub, then run in that folder:

```
pip install -r requirements.txt
python GetLocalEnviroment.py
```

- `GetLocalEnviroment.py`: the window
- `late_core.py`: the calculations, also usable from your own scripts (see the example at the top of the file)
- `test.xyz`: example structure, Ba₃(PO₄)₂
- `tests/`: run with `python -m pytest` (needs `pip install pytest`)

### Building LATE.exe

Use a clean environment: built from Anaconda the file is 140 MB instead of about 50 MB, over GitHub's 100 MB limit.

```
python -m venv build_env
build_env\Scripts\python -m pip install -r requirements.txt pyinstaller
build_env\Scripts\python -m PyInstaller --distpath Application --workpath Application/build Application/LATE.spec
```

## Credits

Code written by Eliot Janssens and made more efficient using Claude ai.

Ghent University, contact: eliot.janssens@ugent.be
