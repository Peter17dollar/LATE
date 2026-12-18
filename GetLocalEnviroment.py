#!/usr/bin/env python3
"""
Local Atomic Topology Extractor (LATE)

An application to extract local atomic environments from crystal structures.
This file is the window; the calculations are in late_core.py.

Run:  python GetLocalEnviroment.py [structure.xyz]

Code written by Eliot Janssens and made more efficient using Claude ai
Version: 2.0
Contact: [eliot.janssens@ugent.be -- Ghent University]
"""

import math
import os
import queue
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font, messagebox, scrolledtext, ttk

import numpy as np

import late_core as late

VERSION = "2.0"
TITLE = "Local Atomic Topology Extractor (LATE)"

PERIODIC_TABLE = [
    "H . . . . . . . . . . . . . . . . He",
    "Li Be . . . . . . . . . . B C N O F Ne",
    "Na Mg . . . . . . . . . . Al Si P S Cl Ar",
    "K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr",
    "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe",
    "Cs Ba La Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn",
    "Fr Ra Ac Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og",
    "",
    ". . . Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu",
    ". . . Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr",
]

COLORS = {
    "H": "#f2f2f2", "Li": "#cc80ff", "Be": "#c2ff00", "B": "#ffb5b5", "C": "#707070",
    "N": "#3050f8", "O": "#ff2a2a", "F": "#90e050", "Na": "#ab5cf2", "Mg": "#8aff00",
    "Al": "#bfa6a6", "Si": "#f0c8a0", "P": "#ff8000", "S": "#f5dc28", "Cl": "#1ff01f",
    "K": "#8f40d4", "Ca": "#3dff00", "Sc": "#c8c8c8", "Ti": "#9fa5ab", "V": "#a6a6ab",
    "Cr": "#8a99c7", "Mn": "#9c7ac7", "Fe": "#e06633", "Co": "#f090a0", "Ni": "#50d050",
    "Cu": "#c88033", "Zn": "#7d80b0", "Ga": "#c28f8f", "Ge": "#668f8f", "As": "#bd80e3",
    "Se": "#ffa100", "Br": "#a62929", "Rb": "#702eb0", "Sr": "#00d800", "Y": "#94ffff",
    "Zr": "#94e0e0", "Nb": "#73c2c9", "Mo": "#54b5b5", "Ag": "#c0c0c0", "Cd": "#ffd98f",
    "In": "#a67573", "Sn": "#668080", "Sb": "#9e63b5", "Te": "#d47a00", "I": "#940094",
    "Cs": "#57178f", "Ba": "#00c900", "La": "#70d4ff", "Ce": "#e0e090", "Eu": "#61ffc7",
    "Tb": "#30ffc7", "Yb": "#00bf38", "Hf": "#4dc2ff", "Ta": "#4da6ff", "W": "#2194d6",
    "Pt": "#d0d0e0", "Au": "#ffd123", "Hg": "#b8b8d0", "Tl": "#a6544d", "Pb": "#575961",
    "Bi": "#9e4fb5", "U": "#008fff",
}

USER_GUIDE = """1. EXPORT FROM VESTA
• Open your structure (CIF, POSCAR, ...).
• Make a supercell: Objects → Boundary, then raise x(max), y(max) and z(max).
  Its shortest side should be more than twice your radius.
• File → Export Data → XYZ. When asked "Do you want to save hidden atoms?", click "No".

2. FIND THE ENVIRONMENTS
• Open the XYZ file. The element list shows what it contains.
• Choose the central element and the radius in Å (3.5 and 3,5 both work):
    2-4 Å    first coordination shell
    4-6 Å    first and second shells
    6-10 Å   extended environment
• Click "Find environments" or press Enter.

3. READ THE RESULT
• Sites: every distinct environment of the element. Site 1 is the one closest to the
  centre of the crystal. "Atoms" is how many atoms with that environment were compared,
  and "Neighbours" is how many atoms lie within the radius.
• Shells: neighbours of the selected site, grouped by element and distance. Click a shell
  to mark it in the 3D view.
• 3D view: drag to rotate, scroll to zoom, double-click to reset.

4. SAVE
• "Save XYZ" saves the selected site, "Save all sites" saves one XYZ file per site.
• "Save neighbour table" writes a CSV file with all distances. If Excel shows it in one
  column, import it with Data → From Text/CSV.
• Files go to a folder named "output" next to your XYZ file, for example
  supercell_filtered_Ba_5.0A_site1.xyz. The central atom is at (0, 0, 0).
  Saving again with the same settings replaces the earlier file.

WARNINGS
• "Incomplete": the sphere sticks out of the supercell, so neighbours are missing.
  Use a larger supercell or a smaller radius.
• "Near the edge": the sphere fits, but reaches the outer layer, which VESTA may have
  filled only partly. Extra sites can appear. A larger supercell removes the doubt.

HOW SITES ARE COMPARED
Two atoms have the same environment if all distances to their neighbours agree within
0.01 Å, and the distances among the nearest neighbours (about 40) agree within 0.02 Å.
Mirror images count as the same. Atoms too close to the edge are left out, because
missing neighbours would make them look different.

Code written by Eliot Janssens and made more efficient using Claude ai
Contact: eliot.janssens@ugent.be
"""


def resource(name):
    """Find a bundled file, both when run from source and from the .exe."""
    here = Path(__file__).resolve().parent
    for folder in (Path(getattr(sys, "_MEIPASS", here)), here, here / "Application"):
        if (folder / name).exists():
            return folder / name
    return None


def shade(color, factor):
    """Blend a #rrggbb colour with white; factor 1 keeps the colour, 0 gives white."""
    rgb = (int(color[i:i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{round(255 + (c - 255) * factor):02x}" for c in rgb)


class StructureView(tk.Canvas):
    """Small rotatable 3D view of an environment."""

    def __init__(self, parent, **options):
        super().__init__(parent, background="white", highlightthickness=0, **options)
        self.environment = None
        self.marked = []
        self.reset_view()
        self.bind("<Configure>", lambda event: self.draw())
        self.bind("<ButtonPress-1>", self._press)
        self.bind("<B1-Motion>", self._drag)
        self.bind("<Double-Button-1>", lambda event: (self.reset_view(), self.draw()))
        self.bind("<MouseWheel>", lambda event: self._zoom(event.delta))
        self.bind("<Button-4>", lambda event: self._zoom(1))   # Linux
        self.bind("<Button-5>", lambda event: self._zoom(-1))

    def reset_view(self):
        self.zoom = 1.0
        self.rotation = self._turn(-1.2, 0) @ self._turn(0, 0.4)[:, [0, 2, 1]][[0, 2, 1]]

    @staticmethod
    def _turn(about_x, about_y):
        cx, sx, cy, sy = math.cos(about_x), math.sin(about_x), math.cos(about_y), math.sin(about_y)
        return (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
                @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]))

    def show(self, environment, marked=()):
        self.environment = environment
        self.marked = list(marked)
        self.draw()

    def _press(self, event):
        self._last = event.x, event.y

    def _drag(self, event):
        dx, dy = event.x - self._last[0], event.y - self._last[1]
        self._last = event.x, event.y
        self.rotation = self._turn(dy * 0.01, dx * 0.01) @ self.rotation
        self.draw()

    def _zoom(self, delta):
        self.zoom = min(max(self.zoom * (1.15 if delta > 0 else 1 / 1.15), 0.3), 8)
        self.draw()

    def draw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        env = self.environment
        if env is None:
            self.create_text(width / 2, height / 2, fill="gray",
                             text="The local environment appears here")
            return

        extent = max(float(env.distances.max()), 1.0) + 0.6
        scale = min(width, height) / 2 / extent * self.zoom
        points = env.coords @ self.rotation.T
        x = width / 2 + points[:, 0] * scale
        y = height / 2 - points[:, 1] * scale
        depth = points[:, 2] / extent  # -1 (far) to 1 (near)
        marked = set(self.marked)

        for i in np.argsort(depth):
            color = COLORS.get(str(env.symbols[i]), "#ff69b4")
            r = (0.55 if i == 0 else 0.38) * scale * (1 + 0.15 * depth[i])
            highlighted = i == 0 or i in marked
            if i in marked:
                start = 0.5 / max(env.distances[i], 0.5)  # from the surface of the central atom
                self.create_line(x[0] + (x[i] - x[0]) * start, y[0] + (y[i] - y[0]) * start,
                                 x[i], y[i], fill="#555555", width=2)
            self.create_oval(x[i] - r, y[i] - r, x[i] + r, y[i] + r,
                             fill=shade(color, 1 if highlighted else 0.5 + 0.2 * depth[i]),
                             outline="black" if highlighted else "#999999",
                             width=2 if highlighted else 1)
            if i == 0:
                self.create_text(x[i], y[i], text=env.symbols[i], font=("Arial", 9, "bold"))

        for row, symbol in enumerate(sorted(set(env.symbols.tolist()), key=late.ATOMIC_NUMBER.get)):
            top = 10 + 20 * row
            self.create_oval(10, top, 22, top + 12, fill=COLORS.get(symbol, "#ff69b4"))
            self.create_text(28, top + 6, text=symbol, anchor="w")


class CrystalFilterGUI:
    def __init__(self, root):
        self.root = root
        self.structure = None
        self.input_path = None
        self.analysis = None       # result shown in the tables
        self.environment = None    # environment of the selected site
        self.shells = []
        self.messages = queue.Queue()
        self.busy = False

        root.title(TITLE)
        self.set_icon()
        self.setup_gui()
        self.fit_to_screen()
        self.update_buttons()

    # ---------------------------------------------------------------- layout

    def set_icon(self):
        icon = resource("LATE_icon.ico")
        if icon:
            try:
                self.root.iconbitmap(default=str(icon))
            except tk.TclError:
                pass  # .ico is only supported on Windows

    def fit_to_screen(self):
        """Centre the window and keep it clear of the taskbar on small screens."""
        self.root.update_idletasks()
        screen_w, screen_h = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        width = min(self.root.winfo_reqwidth(), screen_w - 40)
        height = min(self.root.winfo_reqheight(), int(screen_h * 0.85))
        self.root.geometry(f"{width}x{height}+{(screen_w - width) // 2}+{int(screen_h * 0.02)}")
        self.root.minsize(min(width, 700), min(height, 500))

    def setup_gui(self):
        # Treeview rows do not follow the font size on high-resolution screens
        line = font.nametofont("TkDefaultFont").metrics("linespace")
        ttk.Style(self.root).configure("Treeview", rowheight=line + 6)

        main = ttk.Frame(self.root, padding=10)
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=1)
        main.rowconfigure(3, weight=1)

        header = ttk.Frame(main)
        header.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text=TITLE, font=("Arial", 16, "bold")).grid(row=0, column=0, sticky="w")
        ttk.Label(header, text=f"by Eliot Janssens, Ghent University (version {VERSION})",
                  font=("Arial", 8, "italic"), foreground="gray").grid(row=1, column=0, sticky="w")
        ttk.Button(header, text="User guide", command=self.show_user_guide).grid(row=0, column=1)

        file_frame = ttk.Frame(main)
        file_frame.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        self.open_btn = ttk.Button(file_frame, text="Open XYZ file...", command=self.select_file)
        self.open_btn.pack(side="left")
        self.file_var = tk.StringVar(value="No file selected")
        ttk.Label(file_frame, textvariable=self.file_var).pack(side="left", padx=8)

        params = ttk.Frame(main)
        params.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        ttk.Label(params, text="Central element:").pack(side="left")
        self.element_var = tk.StringVar()
        self.element_box = ttk.Combobox(params, textvariable=self.element_var, width=6)
        self.element_box.pack(side="left", padx=(4, 4))
        ttk.Button(params, text="Periodic table", command=self.open_periodic_table).pack(side="left")
        ttk.Label(params, text="Radius (Å):").pack(side="left", padx=(16, 4))
        self.radius_var = tk.StringVar(value="3.5")
        radius_entry = ttk.Entry(params, textvariable=self.radius_var, width=8)
        radius_entry.pack(side="left")
        self.find_btn = ttk.Button(params, text="Find environments", command=self.process_structure)
        self.find_btn.pack(side="left", padx=16)
        for widget in (self.element_box, radius_entry):
            widget.bind("<Return>", lambda event: self.process_structure())

        panes = ttk.PanedWindow(main, orient="horizontal")
        panes.grid(row=3, column=0, sticky="nsew")
        left = ttk.Frame(panes)
        left.columnconfigure(0, weight=1)
        left.rowconfigure(1, weight=1)
        left.rowconfigure(3, weight=2)
        self.sites_label = tk.StringVar(value="Sites")
        ttk.Label(left, textvariable=self.sites_label).grid(row=0, column=0, sticky="w")
        self.sites_tree = self.make_table(left, 1, 4, {"Site": 60, "Atoms": 70, "Neighbours": 90})
        self.sites_tree.bind("<<TreeviewSelect>>", self.on_site_selected)
        ttk.Label(left, text="Shells of the selected site").grid(row=2, column=0, sticky="w", pady=(8, 0))
        self.shells_tree = self.make_table(
            left, 3, 6, {"Element": 70, "Count": 60, "Mean (Å)": 80, "Range (Å)": 120})
        self.shells_tree.bind("<<TreeviewSelect>>", self.on_shell_selected)
        panes.add(left, weight=1)
        self.view = StructureView(panes, width=420, height=340)
        panes.add(self.view, weight=2)

        actions = ttk.Frame(main)
        actions.grid(row=4, column=0, sticky="ew", pady=8)
        self.save_btn = ttk.Button(actions, text="Save XYZ", command=self.save_selected)
        self.save_all_btn = ttk.Button(actions, text="Save all sites", command=self.save_all)
        self.table_btn = ttk.Button(actions, text="Save neighbour table", command=self.save_table)
        self.folder_btn = ttk.Button(actions, text="Open output folder", command=self.open_output_folder)
        for button in (self.save_btn, self.save_all_btn, self.table_btn, self.folder_btn):
            button.pack(side="left", padx=(0, 6))

        self.log_text = scrolledtext.ScrolledText(main, height=5, width=80, wrap="word", state="disabled")
        self.log_text.grid(row=5, column=0, sticky="ew")
        self.log_text.tag_configure("warning", foreground="#b04000")

        status = ttk.Frame(main)
        status.grid(row=6, column=0, sticky="ew", pady=(6, 0))
        status.columnconfigure(0, weight=1)
        self.status_var = tk.StringVar(value="Open an XYZ file to begin")
        ttk.Label(status, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
        self.progress = ttk.Progressbar(status, mode="indeterminate", length=140)
        self.progress.grid(row=0, column=1)
        self.progress.grid_remove()

    @staticmethod
    def make_table(parent, row, height, columns):
        frame = ttk.Frame(parent)
        frame.grid(row=row, column=0, sticky="nsew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        tree = ttk.Treeview(frame, columns=list(columns), show="headings", height=height, selectmode="browse")
        for name, width in columns.items():
            tree.heading(name, text=name)
            tree.column(name, width=width, anchor="center")
        bar = ttk.Scrollbar(frame, command=tree.yview)
        tree.configure(yscrollcommand=bar.set)
        tree.grid(row=0, column=0, sticky="nsew")
        bar.grid(row=0, column=1, sticky="ns")
        return tree

    def log_message(self, message, tag=None):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", message + "\n", tag or ())
        self.log_text.configure(state="disabled")
        self.log_text.see("end")

    def update_buttons(self):
        def enable(button, condition):
            button.configure(state="normal" if condition and not self.busy else "disabled")
        enable(self.open_btn, True)
        enable(self.find_btn, self.structure is not None)
        for button in (self.save_btn, self.save_all_btn, self.table_btn):
            enable(button, self.environment is not None)
        enable(self.folder_btn, self.input_path is not None and self.output_dir.is_dir())

    # ------------------------------------------------------- background work

    def run_in_background(self, status, work, done):
        """Run work() in a thread so the window stays responsive, then done(result)."""
        self.busy = True
        self.status_var.set(status)
        self.progress.grid()
        self.progress.start(12)
        self.update_buttons()

        def worker():
            try:
                self.messages.put((done, work(), None))
            except Exception as error:
                self.messages.put((done, None, error))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(30, self.poll)

    def poll(self):
        try:
            done, result, error = self.messages.get_nowait()
        except queue.Empty:
            self.root.after(30, self.poll)
            return
        self.busy = False
        self.progress.stop()
        self.progress.configure(value=0)
        self.progress.grid_remove()
        if error is None:
            done(result)
        else:
            self.show_error(error)
        self.update_buttons()

    def show_error(self, error):
        self.status_var.set("Something went wrong, see the message")
        self.log_message(f"Error: {error}", "warning")
        messagebox.showerror("LATE", str(error), parent=self.root)

    # -------------------------------------------------------------- actions

    def select_file(self):
        filename = filedialog.askopenfilename(
            title="Open XYZ file", filetypes=[("XYZ files", "*.xyz"), ("All files", "*.*")])
        if filename:
            self.load_file(filename)

    def load_file(self, filename):
        path = Path(filename).resolve()

        def done(structure):
            self.structure, self.input_path = structure, path
            self.clear_result()
            composition = structure.composition
            summary = ", ".join(f"{n} {symbol}" for symbol, n in composition.items())
            self.file_var.set(f"{path.name}: {len(structure)} atoms ({summary})")
            self.log_message(f"Loaded {path}: {len(structure)} atoms ({summary})")
            for warning in structure.warnings:
                self.log_message(f"Warning: {warning}", "warning")
            self.element_box.configure(values=list(composition))
            if late.normalize_element(self.element_var.get()) not in composition:
                self.element_var.set("")
            self.status_var.set("Choose an element and a radius, then click Find environments")
            self.element_box.focus_set()

        self.run_in_background(f"Reading {path.name}...", lambda: late.read_xyz(path), done)

    def clear_result(self):
        self.analysis = self.environment = None
        self.shells = []
        self.sites_tree.delete(*self.sites_tree.get_children())
        self.shells_tree.delete(*self.shells_tree.get_children())
        self.sites_label.set("Sites")
        self.view.show(None)

    def process_structure(self):
        if self.structure is None or self.busy:
            return
        try:
            text = self.element_var.get().strip()
            if not text:
                raise ValueError("Choose a central element first.")
            element = late.normalize_element(text)
            if element is None:
                raise ValueError(f"'{text}' is not an element symbol.")
            radius = late.parse_radius(self.radius_var.get())
        except ValueError as error:
            self.show_error(error)
            return
        self.element_var.set(element)
        self.clear_result()
        structure = self.structure
        self.run_in_background(f"Comparing {element} atoms...",
                               lambda: late.find_sites(structure, element, radius), self.show_analysis)

    def show_analysis(self, analysis):
        self.analysis = analysis
        for site in analysis.sites:
            self.sites_tree.insert("", "end", iid=str(site.number),
                                   values=(site.number, site.count, site.coordination))
        element, radius, n = analysis.element, analysis.radius, len(analysis.sites)
        self.sites_label.set(f"Sites of {element} within {radius:g} Å")
        self.log_message(f"\n{element}, radius {radius:g} Å: {n} distinct environment{'s' if n != 1 else ''}")
        status = f"Found {n} distinct {element} environment{'s' if n != 1 else ''}"
        if analysis.status == late.TRUNCATED:
            status = "Incomplete environment: the supercell is too small for this radius"
            self.log_message(
                f"Warning: incomplete. A sphere of {radius:g} Å does not fit in this supercell around any "
                f"{element} atom, so neighbours are probably missing and sites cannot be compared. Only the "
                f"atom closest to the centre is shown. Use a larger supercell, or a radius below about "
                f"{analysis.max_radius:.1f} Å.", "warning")
        elif analysis.status == late.LIKELY:
            status += " (near the edge of the supercell)"
            self.log_message(
                "Warning: near the edge. The sphere reaches the outer layer of the supercell, which may be "
                "partly filled. Some sites may not be real; a larger supercell removes the doubt.", "warning")
        self.status_var.set(status)
        self.sites_tree.selection_set("1")

    def environment_of(self, site):
        return late.extract_environment(self.structure, site.index, self.analysis.radius)

    def selected_site(self):
        return self.analysis.sites[int(self.sites_tree.selection()[0]) - 1]

    def on_site_selected(self, event=None):
        if self.analysis is None or not self.sites_tree.selection():
            return
        self.environment = self.environment_of(self.selected_site())
        self.shells = late.shells(self.environment)
        self.shells_tree.delete(*self.shells_tree.get_children())
        for i, shell in enumerate(self.shells):
            self.shells_tree.insert("", "end", iid=str(i), values=(
                shell.symbol, len(shell.members), f"{shell.mean:.3f}",
                f"{shell.minimum:.3f} - {shell.maximum:.3f}"))
        self.view.show(self.environment)
        if self.shells:
            self.shells_tree.selection_set("0")
        self.update_buttons()

    def on_shell_selected(self, event=None):
        selection = self.shells_tree.selection()
        if self.environment is not None and selection:
            self.view.show(self.environment, self.shells[int(selection[0])].members)

    # --------------------------------------------------------------- saving

    @property
    def output_dir(self):
        return self.input_path.parent / "output"

    def output_path(self, site, suffix):
        a = self.analysis
        return self.output_dir / (f"{self.input_path.stem}_filtered_{a.element}_{a.radius}A"
                                  f"_site{site.number}{suffix}")

    def save(self, sites, suffix, write):
        try:
            self.output_dir.mkdir(exist_ok=True)
            for site in sites:
                path = self.output_path(site, suffix)
                write(site, path)
                self.log_message(f"Saved {path}")
        except PermissionError as error:
            self.show_error(f"Could not write {error.filename}.\n"
                            "Is it open in another program, such as Excel?")
        except OSError as error:
            self.show_error(error)
        else:
            self.status_var.set(f"Saved {len(sites)} file{'s' if len(sites) != 1 else ''} in {self.output_dir}")
        self.update_buttons()

    def write_xyz(self, site, path):
        a = self.analysis
        comment = f"Atoms within {a.radius} Angstrom of {a.element} (site {site.number} of {len(a.sites)})"
        if a.status == late.TRUNCATED:
            comment += ", INCOMPLETE: supercell too small"
        late.save_xyz(self.environment_of(site), path, comment)

    def save_selected(self):
        self.save([self.selected_site()], ".xyz", self.write_xyz)

    def save_all(self):
        self.save(self.analysis.sites, ".xyz", self.write_xyz)

    def save_table(self):
        self.save([self.selected_site()], "_neighbours.csv",
                  lambda site, path: late.save_neighbour_table(self.environment_of(site), path))

    def open_output_folder(self):
        if sys.platform == "win32":
            os.startfile(self.output_dir)
        else:
            import subprocess
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(self.output_dir)])

    # -------------------------------------------------------------- windows

    def open_window(self, title):
        window = tk.Toplevel(self.root)
        window.title(title)
        window.transient(self.root)
        window.geometry(f"+{self.root.winfo_rootx() + 40}+{self.root.winfo_rooty() + 40}")
        window.bind("<Escape>", lambda event: window.destroy())
        window.focus_set()
        return window

    def open_periodic_table(self):
        window = self.open_window("Select central element")
        frame = ttk.Frame(window, padding=10)
        frame.pack()
        present = self.structure.composition if self.structure else None

        def select(symbol):
            self.element_var.set(symbol)
            window.destroy()

        for row, line in enumerate(PERIODIC_TABLE):
            if not line:
                frame.rowconfigure(row, minsize=12)
            for column, symbol in enumerate(line.split()):
                if symbol == ".":
                    continue
                available = present is None or symbol in present
                tk.Button(frame, text=symbol, width=3, font=("Arial", 9, "bold"),
                          state="normal" if available else "disabled",
                          background="#cfe8ff" if present and available else "#f0f0f0",
                          command=lambda s=symbol: select(s)).grid(row=row, column=column, padx=1, pady=1)
        if present:
            ttk.Label(frame, text="Only elements in your file can be selected.").grid(
                row=len(PERIODIC_TABLE), column=0, columnspan=18, pady=(8, 0))
        window.grab_set()

    def show_user_guide(self):
        window = self.open_window("LATE user guide")
        text = scrolledtext.ScrolledText(window, wrap="word", font=("Arial", 10), padx=12, pady=10,
                                         width=95, height=34)
        text.pack(fill="both", expand=True)
        text.tag_configure("heading", font=("Arial", 11, "bold"))
        for line in USER_GUIDE.splitlines(keepends=True):
            text.insert("end", line, "heading" if line.strip() and line == line.upper() else ())
        text.configure(state="disabled")


def main():
    if sys.platform == "win32":
        try:  # sharp text on high-resolution screens
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except (AttributeError, OSError):
            pass
    root = tk.Tk()
    app = CrystalFilterGUI(root)
    if len(sys.argv) > 1:  # also makes dropping a file on LATE.exe work
        app.load_file(sys.argv[1])
    root.mainloop()


if __name__ == "__main__":
    main()
