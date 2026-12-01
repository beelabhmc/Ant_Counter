# Ant Counter

Counts ants entering and leaving a hole through each quadrant (NE, SE, SW, NW). Ants are detected by frame differencing (only things that move show up) and tracked between frames with a Kalman filter and Hungarian assignment.

## Contents

- [Set up](#set-up)
- [Common tasks](#common-tasks)
- [All options](#all-options)
- [Circle files](#circle-files)
- [Ground-truth formats](#ground-truth-formats)
- [Ant Annotator](#ant-annotator)
- [Ant Tracking](#ant-tracking)
  - [Inputs](#tracking-inputs) · [Options](#tracking-options) · [GUI](#tracking-in-the-gui) · [CLI](#tracking-from-the-cli) · [Outputs](#tracking-outputs)
- [Hyperparameter Optimization](#hyperparameter-optimization)
- [Regression](#regression)
  - [Inputs](#regression-inputs) · [Options](#regression-options) · [CLI and GUI](#running-regression) · [Outputs](#regression-outputs)

## Set up

1. Install [conda](https://docs.conda.io/projects/conda/en/latest/user-guide/install/index.html).
2. Create the environment (Optuna comes from conda-forge):
   ```bash
   conda create --name ant_counter -c conda-forge --file requirements.txt python=3.9
   conda activate ant_counter
   ```
3. Optional, for dragging and dropping videos onto the GUI: `pip install tkinterdnd2`

Run commands from the `Ant_Counter` folder. `python ant_tracker_modular.py --help` lists every option.

## Common tasks

Paths with spaces need quotes. `\` continues a command on the next line.

```bash
# Open the GUI (Count ants tab + Regression tab)
python ant_tracker_modular.py

# Count ants in one video (needs GX010287_circle.json next to it, or --circle-file)
python ant_tracker_modular.py --run --video /path/to/GX010287.MP4

# Count ants in one video and also write an annotated MP4
python ant_tracker_modular.py --run --video /path/to/GX010287.MP4 --render-video

# Count every video in a folder, using tuned settings
python ant_tracker_modular.py --run --videos /path/to/videos \
    --parameters annotations/ant_tuning_parameters.json

# Count a folder and all its subfolders; stop if any circle is missing
python ant_tracker_modular.py --run --videos /path/to/videos --recursive --strict

# Count videos from different folders
python ant_tracker_modular.py --run --video /data/day1/A.MP4 --video /data/day2/B.MP4

# Use one circle for every video (camera did not move)
python ant_tracker_modular.py --run --videos /path/to/videos --circle-file shared_circle.json

# Open the GUI with a folder already loaded
python ant_tracker_modular.py --gui --videos /path/to/videos --recursive

# Regression: compare tracker counts with hand counts
python ant_tracker_modular.py --regression "regression_test/insample-outputs/in-sample-ground truth.csv" \
    --videos /path/to/videos --parameters annotations/ant_tuning_parameters.json

# Regression, but skip videos that have no circle instead of stopping
python ant_tracker_modular.py --regression counts.csv --videos /path/to/videos --skip-missing-circles

# Regression on a folder and all its subfolders (e.g. one subfolder per day)
python ant_tracker_modular.py --regression counts.csv --videos /path/to/videos --recursive

# Regression on chosen videos from different folders
python ant_tracker_modular.py --regression counts.csv \
    --video /data/day1/GX010287.MP4 --video /data/day2/GX010304.MP4

# Regression on one quadrant only
python ant_tracker_modular.py --regression counts.csv --videos /path/to/videos --quadrant NE

# Regression in the GUI, pre-filled (click Run regression)
python ant_tracker_modular.py --gui --regression counts.csv --videos /path/to/videos

# Tune detection settings with Optuna (50 more trials)
python ant_tracker_modular.py --optimize --ground-truth annotations/ground-truth \
    --videos /path/to/videos --trials 50 --output annotations/optuna_run2

# Run without any questions (scripts, cron jobs)
python ant_tracker_modular.py --run --videos /path/to/videos --no-prompt --code-version v1.2.0
```

## All options

Pick **one mode**: `--run`, `--regression`, `--optimize`, or none (GUI). `--gui` combines with `--run` options or `--regression` to open the GUI pre-filled.

### Modes

| Option | What it does |
|---|---|
| *(none)* | Opens the GUI |
| `--run` | Counts ants in video(s) without the GUI |
| `--gui` | Opens the GUI with the other options pre-filled. With `--regression`, opens the Regression tab. Nothing starts until you click |
| `--regression [CSV_OR_FOLDER]` | Runs the tracker on videos that have hand counts and compares the counts (slope, intercept, R², MAE, RMSE, plot) |
| `--optimize [DATASET]` | Tunes detection settings with Optuna against hand-labeled ant positions |

### Inputs and outputs

| Option | Used by | Default | What it does |
|---|---|---|---|
| `--videos FOLDER` | run, gui, regression, optimize | asked in a terminal | Folder of videos (`.mp4 .MP4 .mov .avi .mkv .m4v`, any letter case) |
| `--video FILE` | run, gui, regression | — | One video instead of a folder. Repeat for several videos from any folders |
| `--ground-truth PATH` | regression, optimize | — | Hand counts (regression; same as giving the path to `--regression`) or labeled positions folder (optimize) |
| `--parameters FILE` | all | built-in values | JSON settings preset, e.g. `annotations/ant_tuning_parameters.json`. `--settings` is the same |
| `--circle-file FILE` | run, gui, regression | per-video files | One circle for every video. See [Circle files](#circle-files) |
| `--output FOLDER` | run, regression, optimize | see below | Where results go |
| `--render-video` | run, regression | off | Also write annotated `<name>_counted.mp4` (slow) |
| `--no-render-video` | run, regression | — | Turn rendering off |
| `--code-version TEXT` | run, regression, optimize | asked (Enter = from git) | GitHub commit/tag/release saved in the run metadata |
| `--no-prompt` | all | off | Error instead of asking for missing inputs (automatic when not in a terminal) |

Default output folders:
- `--run --videos X` → `X/batch_results/`
- `--run --video F` → `./outputs/`
- `--regression --videos X` → `X/regression_results/regression_<date-time>/`
- `--regression --video F` → `<folder of the first video>/regression_results/regression_<date-time>/`
- `--optimize` → the dataset folder or `<videos>/optuna_results/`, with a new `optuna_<date-time>/` per run

### Batch options (`--run`, `--gui`; `--recursive` also with `--regression`)

| Option | Default | What it does |
|---|---|---|
| `--recursive` | off | Include videos in all subfolders of `--videos` (hidden folders are skipped). With `--run`, outputs mirror the folder tree (`videos/a/X.MP4` → `<output>/a/X_*`) |
| `--strict` | off | Stop before starting if any circle is missing or invalid, and stop at the first failed video. Without it, those videos are skipped and listed at the end |

### Regression options

| Option | Default | What it does |
|---|---|---|
| `--quadrant NE\|SE\|SW\|NW` | all | Score one quadrant only |
| `--skip-missing-circles` | off | Skip matched videos with no valid circle (they are listed) instead of stopping |
| `--show-plot` | off | Also open the plot window (the PNG is always saved) |

### Optimization options

| Option | Default | What it does |
|---|---|---|
| `--trials N` | 30 | Number of additional Optuna trials |
| `--match-distance PX` | 25 | How close (original pixels) a detection must be to a label to count as a match |
| `--seed N` | 42 | Random seed for the Optuna sampler |

## Circle files

Every video needs a circle: the hole's center, its radius, and which way is north. It is stored as `<video name>_circle.json`, where the name matches the video file without its extension (`GX010287.MP4` → `GX010287_circle.json`; letter case must match on Linux).

**Making one:** in the GUI's Count ants tab, open the video, click the hole center, then click toward north, set the radius, and click **Save circle…**. Keep the suggested name and save it next to the video. Processing a video also writes the circle it used into the output folder.

File contents (only `circle_params` is required; other fields are informational):

```json
{
  "circle_params": {
    "center": [1883.9, 991.5],
    "radius": 410.0,
    "north_angle": 179.9
  }
}
```

`center` and `radius` are in the video's original pixels. An older form with `north_point: [x, y]` instead of `north_angle` also works.

### Where each mode looks (first match wins)

| Order | Count ants (`--run` and GUI *Find* mode) | Regression (`--regression` and Regression tab) |
|---|---|---|
| 1 | `--circle-file` / **Circle file for all** (used for every video) | `--circle-file` / **Circle file for all** (used for every video) |
| 2 | Next to the video: `videos/GX010287_circle.json` | Next to the video: `videos/GX010287_circle.json` |
| 3 | In the output folder: `<output>/GX010287_circle.json` (same subfolder when `--recursive`) | In the hand-counts folder (the folder holding the ground-truth CSV) |
| 4 | — | In `videos/circles/GX010287_circle.json` |

With subfolders or video files, "next to the video" means in that video's own folder (`videos/day1/GX010289_circle.json`), and `circles/` means a `circles/` folder beside that video.

**Regression does not look in output folders** such as `batch_results/`. If you made circles in the Count ants tab and they were only written to the output folder, copy them next to the videos (or into `videos/circles/`) before running regression.

**Simplest setup that works for every mode:** keep each `<name>_circle.json` next to its video.

```
videos/
  GX010287.MP4
  GX010287_circle.json
  GX010289.MP4
  GX010289_circle.json
```

## Ground-truth formats

There are two different kinds of ground truth.

### Hand counts for regression

**Recommended: one consolidated CSV**, one row per video:

```csv
Video_Title,Colony_ID,Video_Date,NW_Enter,NW_Exit,NE_Enter,NE_Exit,SW_Enter,SW_Exit,SE_Enter,SE_Exit
GX010287,17,10/9/25,18,12,7,9,5,13,4,5
GX010288,17,10/9/25,19,7,15,21,3,1,2,2
GX010499,58,11/5/2025,,,,,,,,
```

- **Required columns:** `Video_Title`, `Colony_ID`, `Video_Date`, plus `<Q>_Enter` and `<Q>_Exit` for each quadrant you counted (`NW`, `NE`, `SW`, `SE`). Underscores or spaces both work (`Video Title`), and case doesn't matter. Extra columns (e.g. `Weather`) are ignored.
- **Counts** are whole numbers ≥ 0. Each quadrant needs both Enter and Exit, or neither.
- **Blank cells are not zero.** A quadrant left blank is not scored; a row left entirely blank (like `GX010499` above) is treated as not counted, and that video is skipped.
- **`Video_Title`** matches the video file name without its extension, ignoring case. `GX010287`, `GX010287.MP4` and `gx010287.mp4` all match `GX010287.mp4`.
- Each title may appear only once.

**Matching:** only videos with both a video file and a counted row are scored. Videos without a row, and rows without a video, are listed as warnings and skipped, so the CSV can list more or fewer videos than the folder. Only the top level of `--videos` is searched unless you add `--recursive` (GUI: **Include subfolders**). If two matched videos have the same name in different subfolders, the run stops and lists them, because one hand-count row can't score both.

**Alternative: a folder of per-video CSVs**, one file per video named `<video name>.csv`, in any of these shapes:

| Shape | Example |
|---|---|
| Long (one row per quadrant) | `quadrant,ins,outs` then `NE,7,9` … (also accepts `enter/exit`, `enters/exits`) |
| Wide (one row) | `NE_in,NE_out,SE_in,SE_out,…` |
| Events (one row per crossing) | `event,quadrant` then `enter,NE` or `exit_SW,SW` |

When you use a folder, **every** `.csv` in it is read as hand counts, so keep it clean: tracker outputs (`*_summary.csv`, `*_counts.csv`, `*_ant_boxes.csv`) or other CSVs in the same folder stop the run with an error. If your consolidated CSV sits in a folder with other files, choose the **CSV file** (not the folder).

### Labeled positions for optimization

One CSV per video in `ground-truth/`, with the same name as the video (`videos/clip01.mp4` ↔ `ground-truth/clip01.csv`), made with the [Ant Annotator](#ant-annotator):

```csv
timestamp,frame,ant_x,ant_y
0.000,0,1650.2,1402.8
0.000,0,1712.5,1388.1
1.001,30,1655.0,1398.4
```

- One row per visible ant per labeled frame.
- `frame` is zero-based; `ant_x`/`ant_y` are in the video's original pixels.
- An `ant_id` column is allowed and ignored. Header case doesn't matter (`Timestamp` works).
- Unlike regression, every label CSV must have a matching video, or the run stops.

## Ant Annotator

Marks ant centers on 30-second clips to make the labeled positions that [Hyperparameter Optimization](#hyperparameter-optimization) uses. One frame per second is annotated (30 frames per clip).

```bash
cd annotations
python ant_annotator.py                                          # click every ant yourself
python ant_annotator.py --tracker ../ant_tracker_modular.py      # start from guessed points
python ant_annotator.py --tracker ../ant_tracker_modular.py --parameters ant_tuning_parameters.json
```

| Option | Mandatory? | What it does |
|---|---|---|
| `--tracker PATH` | optional | Path to `ant_tracker_modular.py`. The tracker runs on each new clip and pre-fills every frame with guessed points. |
| `--parameters JSON` | optional (needs `--tracker`) | Tracker settings for the guesses; tuned settings guess better than the defaults |

1. Choose the **Output folder**, **Add videos**, pick a start time and click **Go — annotate**.
2. On each frame:
   - **Click** to add a point.
   - **Drag** a point to move it.
   - **Right-click** a point to delete it.
   - **Ctrl+Z** undoes.

   Guesses show in yellow, your own points in blue, and points on a confirmed frame in green.
3. Press **Enter** (Confirm frame) when the frame is right, including a frame with no ants; this also moves to the next frame.
   - **Only confirmed frames are saved to the CSV.**
   - Leaving a frame with unconfirmed points asks whether to confirm it.
4. The tracker can't detect ants that stand still, so look for missed ants. Untick **Show guesses** to see the frame clean.

Output, saved after every change:
- `csv/<clip>.csv` with columns `Timestamp, frame, ant_x, ant_y` (no ant IDs)
- `progress/<clip>.json`, which **Open existing annotation** resumes; older files with IDs open fine

Copy the CSVs into your ground-truth folder for `--optimize`. Guessing needs the tracker's packages (numpy, scipy), which the conda environment already has.

## Ant Tracking

Counts ants in one video or many, from the GUI or the command line (CLI). Both give identical results.

### Tracking inputs

Mandatory:

| Input | CLI | GUI (Count ants tab) |
|---|---|---|
| **Videos** (`.mp4 .mov .avi .mkv .m4v`) | `--videos FOLDER`, **or** `--video FILE` (repeat for videos from different folders) | **Videos**: add files from any folders, or drag & drop. **Folder**: choose one folder. |
| **A circle per video** (hole center, radius, north) | `<name>_circle.json` next to the video or in the output folder, **or** one `--circle-file` for all | **Find `<name>_circle.json`** in the input/output folders, **or** **Click it manually** for each video |

**Making circle files:** in the GUI, open the video, click the hole center, then toward north, set the radius, and click **Save circle…**. Keep the suggested name.

In a terminal, a missing video path is asked for instead of causing an error. Before each run (CLI or GUI) you're asked for the **GitHub version** of the code, which is saved in the run's metadata. Press Enter to accept the version detected from git, or pass `--code-version`.

### Tracking options

| CLI | GUI | Default | What it does |
|---|---|---|---|
| `--parameters FILE` | Parameters → **Load…** | built-in | Detection settings, e.g. `annotations/ant_tuning_parameters.json` |
| `--output FOLDER` | Output → **Select output folder…** | `./outputs` (files), `<folder>/batch_results` (folder) | Where results go |
| `--recursive` | **Include subfolders** | off | Also process subfolders; results mirror the folder tree |
| `--strict` | **Strict** | off | Stop instead of skipping on a missing circle or a failed video |
| `--render-video` | **Render annotated MP4** | off (GUI: on for one video) | Write an annotated video (slow) |
| `--circle-file FILE` | — | per-video files | One circle for every video |
| `--code-version TEXT` | asked before each run | asked | GitHub version (commit, tag or release) saved in the metadata |
| `--no-prompt` | — | off | Error instead of asking for missing inputs |
| `--gui` | — | — | Open the GUI with these options pre-filled |

### Tracking in the GUI

```bash
python ant_tracker_modular.py
python ant_tracker_modular.py --gui --videos /path/to/videos --recursive    # pre-filled
```

1. **Choose videos:** click **Add videos…** / **Add a folder's videos…**, or drag them in; or switch to **Folder**.
2. **Check the table:** each video shows *ready*, *missing* or *invalid* (with the reason) for its circle.
3. **Fix missing circles:** double-click a row, then click the center and north.
   - In *Find* mode, also click **Save circle…** so the file is found.
   - In *Click it manually* mode, the circle is used straight away.
4. Optionally load parameters, pick an output folder, and tick **Strict** or **Render**.
5. Click **Process**. Videos without a circle are skipped, unless Strict is on. **Cancel** stops the run.

**Copy CLI command** copies the equivalent command, to run later without the GUI.

### Tracking from the CLI

```bash
# one video (GX010287_circle.json next to it)
python ant_tracker_modular.py --run --video /path/to/GX010287.MP4 --render-video

# a folder and all its subfolders, with tuned settings
python ant_tracker_modular.py --run --videos /path/to/videos --recursive \
    --parameters annotations/ant_tuning_parameters.json --output ./outputs/batch

# videos from different folders
python ant_tracker_modular.py --run --video /data/day1/A.MP4 --video /data/day2/B.MP4
```

Before processing, every circle is checked (`Found 42 video(s) | 40 with circles | 2 missing | 0 invalid`). Videos without a circle are skipped. With `--strict`, the run stops instead.

### Tracking outputs

| File | Contents |
|---|---|
| `<name>_counts.csv` | Each enter/exit event with time and quadrant |
| `<name>_summary.csv` | Enters and exits per quadrant |
| `<name>_ant_boxes.csv` | Each tracked ant's box per frame |
| `<name>_circle.json` | The circle used |
| `<name>_counted.mp4` | Annotated video (if rendering is on) |
| `batch_summary.json` | One per run: processed/skipped/failed videos with reasons, totals |
| `run_metadata.json` | One per run: date, code version, parameter file and exact values used, inputs |

The terminal ends with a list of skipped and failed videos.

Exit codes:
- `0`: done (skipped videos are fine)
- `1`: a video failed (the rest were processed)
- `2`: stopped early

## Hyperparameter Optimization

Tunes detection settings with Optuna against hand-labeled ant positions. CLI only.

| | Option | Notes |
|---|---|---|
| **Mandatory** | `--ground-truth FOLDER` + `--videos FOLDER` | One label CSV per video, same name, columns `timestamp,frame,ant_x,ant_y` (zero-based frames, original pixels; an old `ant_id` column is ignored) |
| | *or* `--optimize DATASET` | Folder containing `ground-truth/` and `videos/` |
| Optional | `--trials N` | Default 30 |
| | `--parameters FILE` | Starting settings |
| | `--match-distance PX` | Default 25: how close a detection must be to a label |
| | `--seed N` | Default 42 |
| | `--output FOLDER` | Default: dataset folder or `<videos>/optuna_results` |
| | `--code-version TEXT` | Saved in the metadata (default: detected from git) |

```bash
python ant_tracker_modular.py --optimize --ground-truth annotations/ground-truth --videos /path/to/videos \
    --trials 50 --output annotations/optuna_run2
```

Each run's results go in a new `optuna_<date-time>/` folder inside the output folder:
- `ant_tuning_parameters.json`: the best settings, ready for `--parameters`
- `optuna_results.json` and `optuna_trials.csv`: scores and every trial
- `run_metadata.json`: date, code version and base settings

The study database stays in the output folder itself, so running again continues the study; use a new output folder to start fresh. Optuna scores detection, not counts, so check the result with a regression run.

## Regression

Compares the tracker's enter/exit counts with hand counts and fits a straight line (slope, intercept, R², MAE, RMSE).

### Regression inputs

Mandatory:

| Input | CLI | GUI (Regression tab) |
|---|---|---|
| **Hand counts:** one CSV (`Video_Title, Colony_ID, Video_Date, NW_Enter, NW_Exit, ...`), or a folder of per-video CSVs | `--regression FILE_OR_FOLDER` | **Choose CSV…** / **Choose folder…**, or drop it |
| **Videos:** matched to `Video_Title` by file name | `--videos FOLDER` (add `--recursive` for subfolders), **or** `--video FILE` (repeat for videos from different folders) | **Folder**: **Choose video folder…**, tick **Include subfolders** if needed. **Video files**: **Add videos…** / **Add a folder's videos…**. Or drop a folder or video files |
| **A circle per matched video:** `<name>_circle.json` next to the video, in the hand-counts folder, or in `<videos>/circles/` | (found automatically) | (found automatically) |

Missing circles stop the run. All of them are listed first.

See [Ground-truth formats](#ground-truth-formats) for the CSV layout and matching rules, and [Circle files](#circle-files) for where circles are found. The CSV can list more or fewer videos than the video folder; only videos present in both are scored.

### Regression options

| CLI | GUI | What it does |
|---|---|---|
| `--recursive` | **Include subfolders** (Folder mode) | Also use videos in subfolders of the video folder |
| `--skip-missing-circles` | **Skip videos without a circle** | Skip those videos instead of stopping |
| `--parameters FILE` | Parameters → **Load…** | Settings to test |
| `--quadrant NE` | **Quadrant** | Score one quadrant only |
| `--circle-file FILE` | **Circle file for all…** | One circle for every video |
| `--output FOLDER` | **Select output folder…** | Default: `<videos>/regression_results` (with video files: next to the first video). Each run gets its own `regression_<date-time>/` folder inside it |
| `--code-version TEXT` | asked before each run | GitHub version saved in the metadata |
| `--render-video` | **Render annotated MP4** | Also write annotated videos |
| `--show-plot` | (always shown) | Open the plot window |

### Running regression

```bash
# CLI
python ant_tracker_modular.py --regression "regression_test/insample-outputs/in-sample-ground truth.csv" \
    --videos /path/to/videos --parameters annotations/ant_tuning_parameters.json --skip-missing-circles

# GUI, pre-filled (or open the GUI and go to the Regression tab)
python ant_tracker_modular.py --gui --regression "regression_test/insample-outputs/in-sample-ground truth.csv" \
    --videos /path/to/videos
```

In the GUI, under **Videos** choose **Folder** (with **Include subfolders** if your videos are in subfolders) or **Video files** (add individual videos from any folders). Check the table of matched videos and their circles, then click **Run regression**. The statistics, the plot and each video's errors appear in the tab.

### Regression outputs

Each run writes to a new `regression_<date-time>/` folder, so earlier results are never overwritten.

| File | Contents |
|---|---|
| `regression_summary.json` | Fit statistics, totals, skipped/unmatched videos, settings |
| `regression_comparison.csv` | Predicted vs hand counts per video and quadrant |
| `regression_results.csv` | One row per plotted point |
| `regression_plot.png` | Predicted vs hand counts, and squared error |
| `regression_run_metadata.json` | Date, code version, git details, parameter file and exact values used, videos and circles |

put photo of regression graph on here
