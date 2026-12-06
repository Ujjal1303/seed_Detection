"""Manual image labeling GUI for the HybridSeedNet dataset expansion.

A human-controlled labeling tool: one image at a time, eight class buttons,
skip/uncertain support, filters, live progress, and crash-safe resumable saves.

Data safety
-----------
The ONLY file this application ever writes is the working copy::

    outputs/reports/manual_labeling_queue_working.csv

It is created as a copy of ``manual_labeling_queue.csv`` on first run, edited
in place afterwards, and written atomically (temporary file + ``os.replace``).
The original queue, ``dataset.csv``, every image, and every dataset folder are
opened read-only.  Rows with ``label_status=blocked_unreadable`` are locked and
cannot be edited.  Model suggestions are displayed as advisory text only -
no control in this application ever copies them into ``manual_label``.

Run from the project root::

    .\\.venv\\Scripts\\python.exe scripts\\manual_labeler_gui.py
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from hybridseednet.data.preprocess_images import convert_to_jpg  # noqa: E402

# --------------------------------------------------------------------------- #
# Constants (the 8 classes and the queue schema come from the real project data)
# --------------------------------------------------------------------------- #
CLASS_NAMES = [
    "License_Kumra_Bad",
    "License_Kumra_Good",
    "License_Usta_Bad",
    "License_Usta_Good",
    "Unlicense_Kumra_Bad",
    "Unlicense_Kumra_Good",
    "Unlicense_Usta_Bad",
    "Unlicense_Usta_Good",
]

EXPECTED_COLUMNS = [
    "queue_id",
    "row_type",
    "image_name",
    "relative_path",
    "alternate_relative_path",
    "candidate_class_from_folder",
    "candidate_class_alternate",
    "existing_csv_label",
    "burst_id",
    "quality_flags",
    "model_suggestion",
    "model_confidence",
    "model_suggestion_alternate",
    "low_confidence",
    "manual_label",
    "reviewer_notes",
    "label_status",
]
EXPECTED_ROWS = 2077
STATUS_BLOCKED = "blocked_unreadable"
STATUS_PENDING = "pending"
STATUS_LABELED = "labeled"
STATUS_SKIP = "skip"

# Columns the reviewer may change; every other column must stay byte-identical.
EDITABLE_COLUMNS = {"manual_label", "reviewer_notes", "label_status"}

DEFAULT_QUEUE = PROJECT_ROOT / "outputs" / "reports" / "manual_labeling_queue.csv"
DEFAULT_WORKING = PROJECT_ROOT / "outputs" / "reports" / "manual_labeling_queue_working.csv"

IMAGE_CACHE_SIZE = 5

# Dark theme palette.
BG = "#1b1c22"
PANEL = "#23252e"
PANEL2 = "#2a2c37"
TEXT = "#e6e6ef"
MUTED = "#9aa0b0"
ACCENT = "#4a90d9"
WARN = "#d9822b"
ENTRY_BG = "#2c2e3a"

# One distinct colour per class: red family = Bad, green family = Good;
# License shades are lighter than the matching Unlicense shade.
CLASS_COLORS = {
    "License_Kumra_Bad": "#a94442",
    "License_Kumra_Good": "#3f7d44",
    "License_Usta_Bad": "#b65a52",
    "License_Usta_Good": "#4a8f52",
    "Unlicense_Kumra_Bad": "#7e3335",
    "Unlicense_Kumra_Good": "#2f6135",
    "Unlicense_Usta_Bad": "#8c3d3a",
    "Unlicense_Usta_Good": "#387040",
}


class LabelingError(Exception):
    """Any safe, expected refusal by the store (validation, locks, paths)."""


# --------------------------------------------------------------------------- #
# Store: all CSV logic, headless-testable, never touches anything but working
# --------------------------------------------------------------------------- #
class LabelingStore:
    def __init__(self, queue_path: Path, working_path: Path):
        self.queue_path = Path(queue_path)
        self.working_path = Path(working_path)
        self.rows: list[dict] = []
        self.fieldnames: list[str] = []
        self.resumed = False

    # -- loading ------------------------------------------------------------ #
    def load(self) -> None:
        q, w = self.queue_path, self.working_path
        if not q.is_file():
            raise LabelingError(f"Original queue not found: {q}")
        if os.path.realpath(q) == os.path.realpath(w):
            raise LabelingError(
                "Working CSV path must differ from the original queue "
                f"(both resolve to {os.path.realpath(q)})."
            )
        original, fields = self._read(q, "original queue")
        self._validate(original, fields, "original queue")
        self.fieldnames = fields

        if w.is_file():
            working, wfields = self._read(w, "working copy")
            self._check_compatible(original, working, wfields)
            self.rows = working
            self.resumed = True
        else:
            self.rows = [dict(r) for r in original]
            self.resumed = False
            self._atomic_save()

    @staticmethod
    def _read(path: Path, label: str) -> tuple[list[dict], list[str]]:
        try:
            with open(path, newline="", encoding="utf-8") as handle:
                reader = csv.DictReader(handle)
                fields = list(reader.fieldnames or [])
                rows = [dict(r) for r in reader]
        except OSError as exc:
            raise LabelingError(f"Cannot read {label} ({path}): {exc}") from exc
        return rows, fields

    @staticmethod
    def _validate(rows: list[dict], fields: list[str], label: str) -> None:
        if fields != EXPECTED_COLUMNS:
            raise LabelingError(
                f"{label} has unexpected columns.\n"
                f"Expected {len(EXPECTED_COLUMNS)} columns, found {len(fields)}: {fields}"
            )
        if len(rows) != EXPECTED_ROWS:
            raise LabelingError(
                f"{label} must contain exactly {EXPECTED_ROWS} rows, found {len(rows)}."
            )
        ids = [r.get("queue_id", "") for r in rows]
        if len(set(ids)) != len(ids):
            raise LabelingError(f"{label} contains duplicate queue_id values.")

    @staticmethod
    def _check_compatible(original: list[dict], working: list[dict],
                          working_fields: list[str]) -> None:
        if working_fields != EXPECTED_COLUMNS:
            raise LabelingError(
                "Working CSV columns do not match the original queue - "
                "refusing to resume (no file was changed)."
            )
        if len(working) != len(original):
            raise LabelingError(
                f"Working CSV has {len(working)} rows but the original queue has "
                f"{len(original)} - refusing to resume (no file was changed)."
            )
        for i, (o, wrow) in enumerate(zip(original, working)):
            if wrow.get("queue_id") != o.get("queue_id") or wrow.get("relative_path") != o.get("relative_path"):
                raise LabelingError(
                    f"Working CSV row {i + 1} does not match the original queue "
                    f"({wrow.get('queue_id')} vs {o.get('queue_id')}) - "
                    "refusing to resume (no file was changed)."
                )
            for col in o:
                if col in EDITABLE_COLUMNS:
                    continue
                if wrow.get(col, "") != o.get(col, ""):
                    raise LabelingError(
                        f"Working CSV row {i + 1} column '{col}' was modified outside "
                        "the labeler - refusing to resume (no file was changed)."
                    )

    # -- saving (atomic, guarded) ------------------------------------------- #
    def _atomic_save(self) -> None:
        w = self.working_path
        if os.path.realpath(w) == os.path.realpath(self.queue_path):
            raise LabelingError("Refusing to write to the original queue file.")
        w.parent.mkdir(parents=True, exist_ok=True)
        tmp = w.with_name(w.name + ".tmp")
        try:
            with open(tmp, "w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=self.fieldnames)
                writer.writeheader()
                writer.writerows(self.rows)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, w)
        except OSError as exc:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise LabelingError(f"Could not save working CSV: {exc}") from exc

    def save(self) -> None:
        """Explicit save (Save Progress button)."""
        self._atomic_save()

    # -- mutations ----------------------------------------------------------- #
    def _mutate(self, index: int, updates: dict, what: str) -> None:
        row = self._row(index)
        if row["label_status"] == STATUS_BLOCKED:
            raise LabelingError(
                f"{row['queue_id']} is blocked_unreadable (zero-byte file) and "
                "cannot be edited."
            )
        before = {k: row.get(k, "") for k in updates}
        row.update(updates)
        try:
            self._atomic_save()
        except Exception:
            row.update(before)
            raise

    def _row(self, index: int) -> dict:
        if not 0 <= index < len(self.rows):
            raise LabelingError(f"Row index {index} out of range.")
        return self.rows[index]

    def apply_label(self, index: int, class_name: str, notes: str | None = None) -> None:
        if class_name not in CLASS_NAMES:
            raise LabelingError(f"Unknown class {class_name!r}.")
        updates = {"manual_label": class_name, "label_status": STATUS_LABELED}
        if notes is not None:
            updates["reviewer_notes"] = notes
        self._mutate(index, updates, "label")

    def apply_skip(self, index: int, notes: str | None = None) -> None:
        updates = {"manual_label": "", "label_status": STATUS_SKIP}
        if notes is not None:
            updates["reviewer_notes"] = notes
        self._mutate(index, updates, "skip")

    def set_notes(self, index: int, notes: str) -> bool:
        """Write ONLY reviewer_notes. Returns True if the value changed."""
        row = self._row(index)
        if row["label_status"] == STATUS_BLOCKED:
            raise LabelingError(
                f"{row['queue_id']} is blocked_unreadable and cannot be edited."
            )
        if row.get("reviewer_notes", "") == notes:
            return False
        self._mutate(index, {"reviewer_notes": notes}, "notes")
        return True

    # -- stats --------------------------------------------------------------- #
    def counts(self) -> dict:
        c = Counter(r.get("label_status", "") for r in self.rows)
        total = len(self.rows)
        blocked = c.get(STATUS_BLOCKED, 0)
        labeled = c.get(STATUS_LABELED, 0)
        skipped = c.get(STATUS_SKIP, 0)
        pending = c.get(STATUS_PENDING, 0)
        actionable = total - blocked
        done = labeled + skipped
        pct = (100.0 * done / actionable) if actionable else 100.0
        return {
            "total": total,
            "labeled": labeled,
            "pending": pending,
            "skipped": skipped,
            "blocked": blocked,
            "actionable": actionable,
            "done": done,
            "pct": pct,
        }


# --------------------------------------------------------------------------- #
# GUI
# --------------------------------------------------------------------------- #
class App(tk.Tk):
    def __init__(self, store: LabelingStore):
        super().__init__()
        self.store = store
        self.title("HybridSeedNet - Manual Labeler")
        self.geometry("1440x900")
        self.minsize(1150, 720)
        self.configure(bg=BG)

        self.filter_mode = "all"
        self.view_indices: list[int] = list(range(len(store.rows)))
        self.view_pos = 0
        self._img_cache: OrderedDict[str, Image.Image] = OrderedDict()
        self._failed: dict[str, str] = {}
        self._photo = None
        self._fit_after = None
        self._last_notes = ""

        self._style()
        self._build_ui()
        self._bind_keys()
        self._rebuild_view(keep_pos=0)
        self._show_current()
        self._update_stats()

        if store.resumed:
            self._set_status("Resumed from existing working CSV.")
        else:
            self._set_status("Working CSV created from the original queue (first run).")

    # -- styling ------------------------------------------------------------- #
    def _style(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT)
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
        style.configure("Muted.TLabel", background=PANEL, foreground=MUTED)
        style.configure("Head.TLabel", background=BG, foreground=TEXT,
                        font=("Segoe UI", 15, "bold"))
        style.configure("Stat.TLabel", background=PANEL, foreground=TEXT,
                        font=("Segoe UI", 10, "bold"))
        style.configure("StatCap.TLabel", background=PANEL, foreground=MUTED,
                        font=("Segoe UI", 8))
        style.configure("Status.TLabel", background=PANEL2, foreground=TEXT,
                        font=("Segoe UI", 9))
        style.configure("TProgressbar", troughcolor=PANEL2, background=ACCENT,
                        thickness=14)
        style.configure("Info.TLabelframe", background=PANEL, foreground=TEXT)
        style.configure("Info.TLabelframe.Label", background=PANEL, foreground=MUTED,
                        font=("Segoe UI", 9, "bold"))

    # -- UI construction ------------------------------------------------------ #
    def _build_ui(self) -> None:
        # Header ------------------------------------------------------------- #
        header = tk.Frame(self, bg=BG)
        header.pack(side="top", fill="x", padx=14, pady=(12, 6))
        tk.Label(header, text="HybridSeedNet  Manual Labeler", bg=BG, fg=TEXT,
                 font=("Segoe UI", 16, "bold")).pack(side="left")
        tk.Label(header,
                 text="human labels only - model suggestions are advisory",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=14, pady=(6, 0))

        stats_bar = tk.Frame(self, bg=PANEL)
        stats_bar.pack(side="top", fill="x", padx=14, pady=(0, 6))
        self.stat_vars: dict[str, tk.StringVar] = {}
        for key, caption in (
            ("total", "Total"), ("labeled", "Labeled"), ("pending", "Pending"),
            ("skipped", "Skipped"), ("blocked", "Blocked"), ("pct", "Complete"),
        ):
            cell = tk.Frame(stats_bar, bg=PANEL)
            cell.pack(side="left", padx=(16, 16), pady=7)
            var = tk.StringVar(value="-")
            self.stat_vars[key] = var
            tk.Label(cell, textvariable=var, bg=PANEL, fg=TEXT,
                     font=("Segoe UI", 13, "bold")).pack(anchor="w")
            tk.Label(cell, text=caption, bg=PANEL, fg=MUTED,
                     font=("Segoe UI", 8)).pack(anchor="w")
        self.progress = ttk.Progressbar(stats_bar, mode="determinate", length=260)
        self.progress.pack(side="right", padx=16, pady=14)

        # Main body ----------------------------------------------------------- #
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 6))
        body.columnconfigure(0, weight=1)
        body.rowconfigure(0, weight=1)

        # Left: preview + info ------------------------------------------------ #
        left = tk.Frame(body, bg=BG)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.rowconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        self.image_frame = tk.Frame(left, bg="#12131a", highlightthickness=1,
                                    highlightbackground="#33353f")
        self.image_frame.grid(row=0, column=0, sticky="nsew")
        self.image_frame.rowconfigure(0, weight=1)
        self.image_frame.columnconfigure(0, weight=1)
        self.image_label = tk.Label(self.image_frame, bg="#12131a", fg=MUTED,
                                    font=("Segoe UI", 12), text="Loading...")
        self.image_label.grid(row=0, column=0, sticky="nsew", padx=8, pady=8)
        self.retry_btn = tk.Button(self.image_frame, text="Retry load once",
                                   command=self._retry_image, bg=WARN, fg="white",
                                   font=("Segoe UI", 9, "bold"), relief="flat",
                                   padx=10, pady=3)
        # placed dynamically under the image when a load fails

        info = tk.Frame(left, bg=BG)
        info.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        info.columnconfigure(0, weight=1)
        info.columnconfigure(1, weight=1)

        self.var_row = tk.StringVar(value="-")
        self.var_status = tk.StringVar(value="-")
        self.var_label = tk.StringVar(value="-")
        self.var_name = tk.StringVar(value="-")
        self.var_path = tk.StringVar(value="-")
        self.var_conflict = tk.StringVar(value="")

        # simple two-column label grid
        def add_info(r, c, caption, var):
            cell = tk.Frame(info, bg=BG)
            cell.grid(row=r, column=c, sticky="ew", padx=(0, 12), pady=1)
            tk.Label(cell, text=caption, bg=BG, fg=MUTED, font=("Segoe UI", 8),
                     width=10, anchor="w").pack(side="left")
            tk.Label(cell, textvariable=var, bg=BG, fg=TEXT, font=("Segoe UI", 9),
                     anchor="w").pack(side="left", fill="x", expand=True)

        add_info(0, 0, "Row", self.var_row)
        add_info(0, 1, "Status", self.var_status)
        add_info(1, 0, "Label", self.var_label)
        add_info(1, 1, "File", self.var_name)
        self.path_label = tk.Label(info, textvariable=self.var_path, bg=BG, fg=MUTED,
                                   font=("Consolas", 8), anchor="w", wraplength=880,
                                   justify="left")
        self.path_label.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))
        self.conflict_label = tk.Label(info, textvariable=self.var_conflict, bg=BG,
                                       fg=WARN, font=("Segoe UI", 9, "bold"),
                                       anchor="w", wraplength=880, justify="left")
        self.conflict_label.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        # Advisory (read-only) ------------------------------------------------ #
        adv = tk.LabelFrame(info, text=" Model suggestion - ADVISORY ONLY, never applied automatically ",
                            bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold"),
                            labelanchor="n")
        adv.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.adv_text = tk.Text(adv, height=4, bg=PANEL, fg=TEXT, relief="flat",
                                font=("Consolas", 9), insertbackground=TEXT,
                                state="disabled", padx=8, pady=6)
        self.adv_text.pack(fill="x")

        # Right: control panel ------------------------------------------------- #
        side = tk.Frame(body, bg=PANEL, width=380, highlightthickness=1,
                        highlightbackground="#33353f")
        side.grid(row=0, column=1, sticky="ns")

        def section(text):
            tk.Label(side, text=text, bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold"),
                     anchor="w").pack(fill="x", padx=14, pady=(12, 4))

        section("1 - ASSIGN CLASS  (keys 1-8)")
        grid = tk.Frame(side, bg=PANEL)
        grid.pack(fill="x", padx=12)
        self.class_buttons: dict[str, tk.Button] = {}
        # 2 columns x 4 rows: License | Unlicense pairs
        order = [
            ("License_Kumra_Bad", "Unlicense_Kumra_Bad"),
            ("License_Kumra_Good", "Unlicense_Kumra_Good"),
            ("License_Usta_Bad", "Unlicense_Usta_Bad"),
            ("License_Usta_Good", "Unlicense_Usta_Good"),
        ]
        for r, pair in enumerate(order):
            grid.rowconfigure(r, weight=1)
            for c, name in enumerate(pair):
                grid.columnconfigure(c, weight=1)
                btn = tk.Button(
                    grid, text=name, bg=CLASS_COLORS[name], fg="white",
                    activebackground=CLASS_COLORS[name], activeforeground="white",
                    font=("Segoe UI", 9, "bold"), relief="flat", bd=0,
                    padx=4, pady=7, cursor="hand2",
                    command=lambda n=name: self._assign(n),
                )
                btn.grid(row=r, column=c, sticky="ew", padx=3, pady=3)
                self.class_buttons[name] = btn

        self.skip_btn = tk.Button(side, text="Skip / Uncertain   (S)",
                                  bg="#8a5a00", fg="white", activeforeground="white",
                                  font=("Segoe UI", 10, "bold"), relief="flat",
                                  pady=8, cursor="hand2", command=self._skip)
        self.skip_btn.pack(fill="x", padx=12, pady=(10, 0))

        section("2 - REVIEWER NOTES (saved with next action)")
        self.notes = tk.Text(side, height=4, bg=ENTRY_BG, fg=TEXT, relief="flat",
                             font=("Segoe UI", 9), insertbackground=TEXT,
                             padx=8, pady=6, wrap="word")
        self.notes.pack(fill="x", padx=12)

        section("3 - NAVIGATION")
        nav = tk.Frame(side, bg=PANEL)
        nav.pack(fill="x", padx=12)
        self.prev_btn = tk.Button(nav, text="< Prev", bg=PANEL2, fg=TEXT,
                                  relief="flat", pady=6, cursor="hand2",
                                  command=self._prev)
        self.prev_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
        self.next_btn = tk.Button(nav, text="Next >", bg=PANEL2, fg=TEXT,
                                  relief="flat", pady=6, cursor="hand2",
                                  command=self._next)
        self.next_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))
        nav2 = tk.Frame(side, bg=PANEL)
        nav2.pack(fill="x", padx=12, pady=(6, 0))
        tk.Label(nav2, text="Go to image #", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9)).pack(side="left")
        self.goto_entry = tk.Entry(nav2, bg=ENTRY_BG, fg=TEXT, insertbackground=TEXT,
                                   relief="flat", width=8, font=("Segoe UI", 10))
        self.goto_entry.pack(side="left", padx=8)
        self.goto_entry.bind("<Return>", lambda e: self._goto())
        tk.Button(nav2, text="Go", bg=ACCENT, fg="white", relief="flat",
                  padx=12, pady=2, cursor="hand2", command=self._goto).pack(side="left")

        section("4 - FILTER")
        filters = tk.Frame(side, bg=PANEL)
        filters.pack(fill="x", padx=12)
        self.filter_btns: dict[str, tk.Button] = {}
        for i, (mode, caption) in enumerate([
            ("all", "All"), ("pending", "Pending"), ("labeled", "Labeled"),
            ("skipped", "Skipped"), ("blocked", "Blocked"),
        ]):
            b = tk.Button(filters, text=caption, bg=PANEL2, fg=TEXT, relief="flat",
                          pady=5, cursor="hand2",
                          command=lambda m=mode: self._set_filter(m))
            b.grid(row=i // 3, column=i % 3, sticky="ew", padx=2, pady=2)
            filters.columnconfigure(i % 3, weight=1)
            self.filter_btns[mode] = b

        section("5 - ACTIONS")
        acts = tk.Frame(side, bg=PANEL)
        acts.pack(fill="x", padx=12)
        self.open_btn = tk.Button(acts, text="Open Original Image",
                                  bg=PANEL2, fg=TEXT, relief="flat", pady=7,
                                  cursor="hand2", command=self._open_original)
        self.open_btn.pack(fill="x", pady=(0, 6))
        self.save_btn = tk.Button(acts, text="Save Progress  (Ctrl+S)",
                                  bg="#2f6f43", fg="white", relief="flat", pady=7,
                                  cursor="hand2", command=self._save_progress)
        self.save_btn.pack(fill="x")

        tk.Label(side,
                 text="Shortcuts:  <- / -> navigate   1-8 assign   S skip   Ctrl+S save",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 8), justify="left",
                 wraplength=340).pack(fill="x", padx=14, pady=(14, 10))

        # Status bar ----------------------------------------------------------- #
        bar = tk.Frame(self, bg=PANEL2)
        bar.pack(side="bottom", fill="x")
        self.status_var = tk.StringVar(value="Ready.")
        tk.Label(bar, textvariable=self.status_var, bg=PANEL2, fg=TEXT,
                 font=("Segoe UI", 9), anchor="w").pack(
            side="left", fill="x", expand=True, padx=12, pady=5)
        tk.Label(bar, text=f"working: {self.store.working_path}", bg=PANEL2,
                 fg=MUTED, font=("Consolas", 8), anchor="e").pack(
            side="right", padx=12)

        self.image_frame.bind("<Configure>", self._on_image_resize)

    def _bind_keys(self) -> None:
        self.bind("<KeyPress>", self._on_keypress)

    # -- keyboard -------------------------------------------------------------- #
    def _on_keypress(self, event) -> str | None:
        focused = self.focus_get()
        in_text = isinstance(focused, (tk.Text, tk.Entry))
        ctrl = bool(event.state & 0x4)
        if ctrl and event.keysym.lower() == "s":
            self._save_progress()
            return "break"
        if in_text:
            return None
        key = event.keysym
        if key == "Left":
            self._prev()
            return "break"
        if key == "Right":
            self._next()
            return "break"
        if key in "12345678":
            self._assign(CLASS_NAMES[int(key) - 1])
            return "break"
        if key.lower() == "s":
            self._skip()
            return "break"
        return None

    # -- view / navigation ------------------------------------------------------ #
    def _filter_match(self, row: dict) -> bool:
        status = row.get("label_status", "")
        if self.filter_mode == "all":
            return True
        if self.filter_mode == "pending":
            return status == STATUS_PENDING
        if self.filter_mode == "labeled":
            return status == STATUS_LABELED
        if self.filter_mode == "skipped":
            return status == STATUS_SKIP
        if self.filter_mode == "blocked":
            return status == STATUS_BLOCKED
        return True

    def _rebuild_view(self, keep_idx: int | None = None, keep_pos: int | None = None) -> None:
        self.view_indices = [i for i, r in enumerate(self.store.rows)
                             if self._filter_match(r)]
        if keep_idx is not None and keep_idx in self.view_indices:
            self.view_pos = self.view_indices.index(keep_idx)
        elif self.view_indices:
            if keep_pos is not None:
                self.view_pos = min(max(keep_pos, 0), len(self.view_indices) - 1)
            else:
                self.view_pos = min(self.view_pos, len(self.view_indices) - 1)
        else:
            self.view_pos = 0
        for mode, btn in self.filter_btns.items():
            btn.configure(bg=ACCENT if mode == self.filter_mode else PANEL2,
                          fg="white" if mode == self.filter_mode else TEXT)

    @property
    def current_idx(self) -> int | None:
        if not self.view_indices:
            return None
        self.view_pos = min(max(self.view_pos, 0), len(self.view_indices) - 1)
        return self.view_indices[self.view_pos]

    def _flush_notes(self) -> bool:
        """Save edited notes for the current row (notes column only)."""
        idx = self.current_idx
        if idx is None:
            return True
        row = self.store.rows[idx]
        if row["label_status"] == STATUS_BLOCKED:
            return True
        text = self.notes.get("1.0", "end-1c")
        try:
            self.store.set_notes(idx, text)
        except LabelingError as exc:
            messagebox.showerror("Could not save notes", str(exc), parent=self)
            return False
        return True

    def _prev(self) -> None:
        if not self.view_indices:
            return
        if not self._flush_notes():
            return
        if self.view_pos > 0:
            self.view_pos -= 1
            self._show_current()
        else:
            self._set_status("Already at the first image in this filter.")

    def _next(self) -> None:
        if not self.view_indices:
            return
        if not self._flush_notes():
            return
        if self.view_pos < len(self.view_indices) - 1:
            self.view_pos += 1
            self._show_current()
        else:
            self._set_status("Already at the last image in this filter.")

    def _goto(self) -> None:
        raw = self.goto_entry.get().strip()
        if not raw.isdigit():
            messagebox.showwarning("Go to image",
                                   "Enter a row number between 1 and "
                                   f"{len(self.store.rows)}.", parent=self)
            return
        target = int(raw) - 1
        if not 0 <= target < len(self.store.rows):
            messagebox.showwarning("Go to image",
                                   f"Number must be between 1 and "
                                   f"{len(self.store.rows)}.", parent=self)
            return
        if not self._flush_notes():
            return
        if target not in self.view_indices:
            self.filter_mode = "all"
            self._rebuild_view(keep_idx=target)
            self._set_status(f"Filter switched to All to show row {target + 1}.")
        else:
            self.view_pos = self.view_indices.index(target)
        self._show_current()

    def _set_filter(self, mode: str) -> None:
        if mode == self.filter_mode:
            return
        if not self._flush_notes():
            return
        keep = self.current_idx
        self.filter_mode = mode
        self._rebuild_view(keep_idx=keep)
        if keep not in self.view_indices and self.view_indices:
            self.view_pos = 0
        self._show_current()
        self._set_status(f"Filter: {mode} ({len(self.view_indices)} images).")

    # -- actions ----------------------------------------------------------------- #
    def _require_editable(self) -> int | None:
        idx = self.current_idx
        if idx is None:
            messagebox.showinfo("Nothing to label",
                                "No image is selected in the current filter.",
                                parent=self)
            return None
        if self.store.rows[idx]["label_status"] == STATUS_BLOCKED:
            messagebox.showwarning(
                "Row locked",
                f"{self.store.rows[idx]['queue_id']} is blocked_unreadable "
                "(zero-byte file) and cannot be labeled or skipped.",
                parent=self)
            return None
        return idx

    def _assign(self, class_name: str) -> None:
        idx = self._require_editable()
        if idx is None:
            return
        notes = self.notes.get("1.0", "end-1c")
        try:
            self.store.apply_label(idx, class_name, notes)
        except LabelingError as exc:
            messagebox.showerror("Could not save label", str(exc), parent=self)
            return
        self._last_notes = notes
        self._set_status(f"Saved label {class_name} for "
                         f"{self.store.rows[idx]['queue_id']}.")
        self._advance_after_action(idx)

    def _skip(self) -> None:
        idx = self._require_editable()
        if idx is None:
            return
        notes = self.notes.get("1.0", "end-1c")
        try:
            self.store.apply_skip(idx, notes)
        except LabelingError as exc:
            messagebox.showerror("Could not save skip", str(exc), parent=self)
            return
        self._last_notes = notes
        self._set_status(f"Skipped {self.store.rows[idx]['queue_id']}.")
        self._advance_after_action(idx)

    def _advance_after_action(self, old_idx: int) -> None:
        """Requirement: after a saved label, go to the next PENDING image
        in the active filter (wrap forward); fall back to the next image."""
        old_view = list(self.view_indices)
        old_pos = old_view.index(old_idx) if old_idx in old_view else -1
        order = (old_view[old_pos + 1:] + old_view[:old_pos + 1]
                 if old_pos >= 0 else old_view)
        rows = self.store.rows
        target = next((i for i in order
                       if rows[i]["label_status"] == STATUS_PENDING), None)
        if target is None:
            target = next((i for i in order if i != old_idx), old_idx)
            note = " - no pending images left in this filter"
        else:
            note = ""
        self._rebuild_view(keep_idx=old_idx)
        if target in self.view_indices:
            self.view_pos = self.view_indices.index(target)
        elif self.view_indices:
            self.view_pos = min(old_pos if old_pos >= 0 else 0,
                                len(self.view_indices) - 1)
        self._show_current()
        if note:
            self._set_status(self.status_var.get() + note)

    def _save_progress(self) -> None:
        if not self._flush_notes():
            return
        try:
            self.store.save()
        except LabelingError as exc:
            messagebox.showerror("Save failed", str(exc), parent=self)
            return
        self._set_status(f"Progress saved at {time.strftime('%H:%M:%S')}.")

    def _open_original(self) -> None:
        idx = self.current_idx
        if idx is None:
            return
        rel = self.store.rows[idx]["relative_path"]
        path = PROJECT_ROOT / "dataset" / rel
        if not path.is_file():
            messagebox.showwarning("File not found",
                                   f"The original image does not exist:\n{path}",
                                   parent=self)
            return
        try:
            os.startfile(str(path))  # noqa: S606 - deliberate: open in default viewer
        except OSError as exc:
            messagebox.showerror("Could not open image", str(exc), parent=self)

    def _retry_image(self) -> None:
        idx = self.current_idx
        if idx is None:
            return
        rel = self.store.rows[idx]["relative_path"]
        self._failed.pop(rel, None)
        self._img_cache.pop(rel, None)
        self._show_current(loading_note="Retrying once...")

    # -- image loading ----------------------------------------------------------- #
    def _load_image(self, row: dict) -> tuple[Image.Image | None, str | None]:
        rel = row["relative_path"]
        if rel in self._img_cache:
            self._img_cache.move_to_end(rel)
            return self._img_cache[rel], None
        if rel in self._failed:
            return None, self._failed[rel]
        path = PROJECT_ROOT / "dataset" / rel
        try:
            if not path.is_file():
                raise FileNotFoundError(f"file not found: {path}")
            if path.stat().st_size == 0:
                raise OSError("zero-byte file (no image data)")
            image = convert_to_jpg(path)
            if image is None:
                raise OSError("decoder returned no image")
        except Exception as exc:  # noqa: BLE001 - one bad file must not crash the GUI
            msg = f"{type(exc).__name__}: {exc}"
            self._failed[rel] = msg
            return None, msg
        self._img_cache[rel] = image
        while len(self._img_cache) > IMAGE_CACHE_SIZE:
            self._img_cache.popitem(last=False)
        return image, None

    def _on_image_resize(self, _event=None) -> None:
        if self._fit_after is not None:
            self.after_cancel(self._fit_after)
        self._fit_after = self.after(120, self._render_image)

    def _render_image(self) -> None:
        self._fit_after = None
        if not hasattr(self, "_current_image"):
            return
        image = self._current_image
        if image is None:
            return
        max_w = max(self.image_frame.winfo_width() - 24, 100)
        max_h = max(self.image_frame.winfo_height() - 24, 100)
        scale = min(max_w / image.width, max_h / image.height, 1.0)
        size = (max(1, int(image.width * scale)), max(1, int(image.height * scale)))
        fitted = image.resize(size, Image.Resampling.BILINEAR)
        self._photo = ImageTk.PhotoImage(fitted)
        self.retry_btn.pack_forget()
        self.image_label.configure(image=self._photo, text="")

    # -- current row display ------------------------------------------------------ #
    def _show_current(self, loading_note: str | None = None) -> None:
        idx = self.current_idx
        for btn in self.class_buttons.values():
            btn.configure(state="normal", bd=0, relief="flat")
        self.skip_btn.configure(state="normal")
        self.notes.configure(state="normal")
        self.prev_btn.configure(state="normal" if self.view_pos > 0 else "disabled")
        self.next_btn.configure(
            state="normal" if self.view_pos < len(self.view_indices) - 1 else "disabled")

        if idx is None:
            self.var_row.set("-")
            self.var_status.set("no images in this filter")
            self.var_label.set("-")
            self.var_name.set("-")
            self.var_path.set("")
            self.var_conflict.set("")
            self._set_advisory("")
            self.image_label.configure(image="", text="No images match this filter.")
            self._photo = None
            self.retry_btn.pack_forget()
            self._last_notes = ""
            self.notes.delete("1.0", "end")
            return

        row = self.store.rows[idx]
        blocked = row["label_status"] == STATUS_BLOCKED

        self.var_row.set(f"{idx + 1} / {len(self.store.rows)}   "
                         f"(view {self.view_pos + 1} of {len(self.view_indices)})")
        self.var_status.set(row["label_status"])
        label = row["manual_label"] or "(none)"
        self.var_label.set(label)
        self.var_name.set(row["image_name"])
        self.var_path.set(str(PROJECT_ROOT / "dataset" / row["relative_path"]))

        # conflict banner
        if row["row_type"] == "conflict":
            self.var_conflict.set(
                f"CONFLICT - folder says {row['candidate_class_from_folder']}  vs  "
                f"{row['candidate_class_alternate']}   (dataset.csv: "
                f"{row['existing_csv_label'] or 'n/a'})  ->  pick ONE correct class"
                + (f"   [flags: {row['quality_flags']}]" if row["quality_flags"] else "")
            )
        elif row["quality_flags"] and not blocked:
            self.var_conflict.set(f"Quality flags: {row['quality_flags']}")
        elif blocked:
            self.var_conflict.set(
                f"LOCKED - {row['quality_flags'] or 'blocked_unreadable'} "
                "(cannot be labeled; excluded from expansion)"
            )
        else:
            self.var_conflict.set("")

        # advisory panel (read-only, never applied)
        lines = []
        if row["model_suggestion"]:
            low = "  LOW CONFIDENCE" if row["low_confidence"] == "True" else ""
            conf = row["model_confidence"] or "?"
            lines.append(f"model : {row['model_suggestion']}  ({conf}){low}")
        else:
            lines.append("model : (no suggestion - file unreadable)")
        lines.append(f"folder: {row['candidate_class_from_folder']}"
                     + (f"   alt: {row['candidate_class_alternate']}"
                        if row["candidate_class_alternate"] else ""))
        if row["burst_id"]:
            lines.append(f"burst : {row['burst_id']}   "
                         f"queue: {row['queue_id']}   type: {row['row_type']}")
        self._set_advisory("\n".join(lines))

        # notes widget
        self.notes.delete("1.0", "end")
        self.notes.insert("1.0", row.get("reviewer_notes", ""))
        self._last_notes = row.get("reviewer_notes", "")

        if blocked:
            self.notes.configure(state="disabled")
            self.skip_btn.configure(state="disabled")
            for btn in self.class_buttons.values():
                btn.configure(state="disabled")

        # highlight current label
        if row["label_status"] == STATUS_LABELED and row["manual_label"] in self.class_buttons:
            b = self.class_buttons[row["manual_label"]]
            b.configure(bd=3, relief="ridge")

        # image
        self._current_image = None
        if blocked:
            self.image_label.configure(
                image="", text="LOCKED ROW - zero-byte file\n"
                               "This record stays exactly as it is; nothing to display.")
            self._photo = None
            self.retry_btn.pack_forget()
            return

        image, err = self._load_image(row)
        if image is None:
            self.image_label.configure(
                image="",
                text=f"Image could not be loaded\n\n{row['relative_path']}\n\n"
                     f"{err}\n\n(This file will not be retried automatically.)")
            self._photo = None
            self.retry_btn.pack(side="bottom", pady=(0, 12))
            return
        self._current_image = image
        if loading_note:
            self.image_label.configure(text=loading_note)
        self._render_image()

    def _set_advisory(self, text: str) -> None:
        self.adv_text.configure(state="normal")
        self.adv_text.delete("1.0", "end")
        self.adv_text.insert("1.0", text)
        self.adv_text.configure(state="disabled")

    # -- stats / status ------------------------------------------------------------ #
    def _update_stats(self) -> None:
        c = self.store.counts()
        self.stat_vars["total"].set(str(c["total"]))
        self.stat_vars["labeled"].set(str(c["labeled"]))
        self.stat_vars["pending"].set(str(c["pending"]))
        self.stat_vars["skipped"].set(str(c["skipped"]))
        self.stat_vars["blocked"].set(str(c["blocked"]))
        self.stat_vars["pct"].set(f"{c['pct']:.1f}%")
        self.progress.configure(maximum=max(c["actionable"], 1), value=c["done"])

    def _set_status(self, text: str) -> None:
        self.status_var.set(text)
        self._update_stats()


# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Safe manual labeling GUI for the HybridSeedNet queue.")
    parser.add_argument("--queue", type=Path, default=DEFAULT_QUEUE,
                        help="original queue CSV (read-only)")
    parser.add_argument("--working-csv", type=Path, default=DEFAULT_WORKING,
                        help="working copy this app creates and edits")
    args = parser.parse_args()

    try:
        store = LabelingStore(args.queue, args.working_csv)
        store.load()
    except LabelingError as exc:
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Labeler cannot start", str(exc))
        root.destroy()
        sys.exit(1)

    app = App(store)
    app.mainloop()


if __name__ == "__main__":
    main()
