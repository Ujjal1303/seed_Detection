# HybridSeedNet Manual Labeler (GUI)

A beginner-friendly desktop tool for **manually** labeling the 2,077-image
labeling queue. You look at one image, click the correct class (or Skip), and
the tool saves your decision. Nothing is ever labeled automatically.

## Install dependencies

None — it uses only what the project venv already has:

- Python 3.10 (`.venv`)
- Pillow (image display)
- tkinter (bundled with Python)
- `pillow-heif` for the one `.HEIC` image (already installed)

## Launch (from the project root `F:\hybrid-seed-net`)

```powershell
.\.venv\Scripts\python.exe scripts\manual_labeler_gui.py
```

## Layout

- **Top** — live stats (Total / Labeled / Pending / Skipped / Blocked /
  Complete) and a progress bar.
- **Center-left** — large image preview (aspect ratio preserved), row number,
  status, current label, full file path, conflict warnings, and a read-only
  *advisory* panel showing the model's suggestion.
- **Right** — 8 class buttons, Skip, reviewer notes, navigation, filters,
  Open Original Image, Save Progress.

## How to select a class

1. Use **Next / Prev** (or `←` / `→`) to reach an image, or **Go to image #**.
2. Look at the image. If unsure, open the original with **Open Original Image**.
3. Click the correct class button — or press keys **1–8**:
   `1 License_Kumra_Bad`, `2 License_Kumra_Good`, `3 License_Usta_Bad`,
   `4 License_Usta_Good`, `5 Unlicense_Kumra_Bad`, `6 Unlicense_Kumra_Good`,
   `7 Unlicense_Usta_Bad`, `8 Unlicense_Usta_Good`.
4. The tool saves first, then jumps to the **next pending** image in the
   current filter.

> The `model:` line in the advisory panel is a prediction from the trained
> checkpoint. It is **advisory only** — never copy it without checking the
> image yourself. The tool will never apply it for you.

## How to skip an uncertain image

Click **Skip / Uncertain** (or press `S`). `manual_label` stays blank,
`label_status` becomes `skip`. Add a reason in **reviewer notes** if you like —
notes are saved together with the action.

## Reviewer notes

The notes box is bound to the current row. It is saved automatically with the
next label/skip action, when you navigate, or with **Save Progress (Ctrl+S)**.
Editing notes only ever changes the `reviewer_notes` column — it can never
change an existing label or status.

## Save and resume

- Every label/skip is saved **automatically** (atomic write: temp file +
  replace), so closing the app never loses work.
- **Save Progress** performs an explicit save.
- On the next launch the tool resumes from the working CSV exactly where you
  left off.

## Where the data lives

| File | Role |
|---|---|
| `outputs/reports/manual_labeling_queue.csv` | Original queue — **read-only, never modified** |
| `outputs/reports/manual_labeling_queue_working.csv` | Your working copy — the **only** file the tool writes (created on first run) |

The tool refuses to start if the working copy does not match the original
queue (row count, order, and all non-editable columns).

### Blocked rows

The 190 `blocked_unreadable` (zero-byte) rows are **locked**: class buttons,
Skip, and notes are disabled for them. They stay exactly as they are.

### Filters

**All / Pending / Labeled / Skipped / Blocked** narrow the navigation set.
Navigation, Prev/Next, and "next pending after labeling" all operate inside
the active filter. **Go to image #** uses the absolute row number (1–2077)
and switches to the All filter if needed.

### Broken images

If an image cannot be found or decoded, a warning appears instead of a crash.
The failed file is **not retried automatically**; a *Retry load once* button is
offered if you want a single manual retry.

## Exporting completed labels (for later validation)

```powershell
.\.venv\Scripts\python.exe -c "import csv; rows=list(csv.DictReader(open('outputs/reports/manual_labeling_queue_working.csv',encoding='utf-8'))); print('labeled',sum(r['label_status']=='labeled' for r in rows),'skip',sum(r['label_status']=='skip' for r in rows),'pending',sum(r['label_status']=='pending' for r in rows))"
```

Or open `manual_labeling_queue_working.csv` in Excel — it has the same 17
columns and row order as the original queue. Only `manual_label`,
`label_status`, and `reviewer_notes` ever differ.

## Safety rules built into the tool

1. Writes **only** `manual_labeling_queue_working.csv` (atomic saves).
2. Original queue, `dataset/`, `dataset_processed/`, `dataset_segmented/`,
   `dataset.csv`, splits, and configs are never opened for writing.
3. All 2,077 rows, all 17 columns, original row order preserved.
4. Blocked rows are uneditable; nothing is ever deleted or renamed.
5. Model suggestions are never copied into `manual_label`.
6. Corrupt/missing images show a warning — never a crash, never auto-retry.

## Shortcuts

| Key | Action |
|---|---|
| `←` / `→` | Previous / next image |
| `1`–`8` | Assign the matching class |
| `S` | Skip / uncertain |
| `Ctrl+S` | Save progress |
| `Enter` (in Go-to box) | Jump to row |
