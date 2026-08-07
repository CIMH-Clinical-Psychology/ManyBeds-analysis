# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Analysis pipeline for **ManyBeds**, a multi-lab EEG study (SART wake task + overnight SLEEP recordings).
Around a dozen labs (`C01`, `C02`, ... — lab IDs are always `C` + two digits) each upload raw recordings
in whatever native format their hardware produces (VHDR/BrainVision, EDF, BDF, GDF, FIF, Nihon Kohden
`.EEG`) into their own Nextcloud folder. This repo turns that heterogeneous inbox into checked,
harmonized data, and tracks the status of every recording.

There is no top-level package/build system — this is a loose collection of scripts run directly with
`python <script>.py`, plus the `meg_utils` git submodule (a separate shared library used across
multiple projects; see its own `meg_utils/CLAUDE.md`).

## Commands

- `automatization.py` is the (planned) hourly ingest job, but it is **work in progress and not
  runnable end-to-end**: it is written as Spyder `#%%` cells and stops at a deliberate `asdf`
  placeholder right after the check loop. Run it cell by cell, not as `python automatization.py`.
- Generate an HTML QA report for one recording: `python create_report.py` (pops a GUI file picker via
  `sleep_utils.gui.choose_file`) or `data_checks.RawRecording(file).create_report()` from a
  script/REPL
- This repo itself has no test suite. The only tests live in the `meg_utils` submodule:
  `cd meg_utils && pytest tests/ -v` (see `meg_utils/CLAUDE.md` for single-test invocation)
- Pull in upstream `meg_utils` changes: `python meg_utils/_synchronize_meg_utils.py`

## Architecture

### Data flow

Each lab's Nextcloud folder is `config.nextcloud_dir/C??/`, with an `Upload/` subfolder labs drop new
files into and a `C??_export.csv` tracking participant status (`exp_status`, `exp_condition`:
`wake`→SART, `sleep`→SLEEP). `automatization.py` is meant to be the hourly ingest hub (find new
recordings in `Upload/`, wrap each in a `data_checks.RawRecording`, validate, then move/copy it into
permanent storage) but is **actively being rewritten and is currently not runnable end-to-end** — read
it before relying on it, don't assume the version you last saw is current. The durable, working piece
of the pipeline is `data_checks.RawRecording` (see below); `copy_to_flstorage()` on it already
implements the "copy to permanent raw data storage" step, it's just not wired up from
`automatization.py` yet.

Filename convention throughout the codebase: `{lab_id}_{subj_id}_{condition}.{ext}`, where `subj_id`
is a 6-character alnum uppercase code (e.g. `A2G15X`) and `condition` is `SART` or `SLEEP`. `.EEG` is
ambiguous between BrainVision and Nihon Kohden: if a matching `.vhdr` sits next to it, it's the data
companion of a BrainVision `.vhdr`/`.vmrk`/`.eeg` triplet (only the `.vhdr` is treated as "the"
recording); otherwise it's assumed to be a standalone Nihon Kohden file.

### `data_checks.py` — the core validation module, built around `RawRecording`

`RawRecording(eeg_file, run_checks=True)` represents one recording end to end and is the object
everything else builds on (`create_report.py`, `automatization.py`'s ingest logic). It covers the
input side only: an as-yet unpreprocessed sleep/wake recording plus its sidecars, from the lab's
upload through the checks to permanent storage.

- `lab_id` / `subj_id` / `condition` / `file_id` are lazily-computed read-only `@property`s (backed by
  `infer_lab_id` / `infer_participant_id` / `infer_condition` — string/path heuristics, no file content
  is read to infer these). `location` reports whether the file currently lives under
  `config.data_dir` (`'flstorage'`) or `config.nextcloud_dir` (`'nextcloud'`).
- On construction: `mne.io.read_raw(eeg_file, preload=False)` is attempted as a load sanity check
  (failure goes through `log()`, not a raised exception), then `list_sidecars()` finds every other
  file next to it that shares the same `subj_id` and classifies it — `.log` → `log_files`, `.mat` →
  `mat_files`, BrainVision `.eeg`/`.dat`/`.vmrk` companions → `vhdr_data`/`vhdr_marker`, anything else →
  `other_files` (+ a warning). If `run_checks=True` (the default), `run_checks()` then runs
  `verify_sidecars()` — asserting the expected sidecar counts per condition (SART: 2 log + 2 mat,
  SLEEP: 1 log + 0 mat) and re-validating each log file's content.
- `log(level, msg)` is the shared error/warning path, used everywhere instead of raising. `level` is
  `'warn'`/`'warning'` or `'error'` (see the module-level `LEVELS` dict). Each message is prefixed with
  the `file_id`, collected in `self.logs['warning']` / `self.logs['error']`, and written out
  immediately through the module `logger` — a stdlib `logging.Logger` with its own console handler and
  a rotating `FileHandler` on `config.nextcloud_dir/automatization.log` (5 MB, truncated rather than
  backed up, see `TruncatingFileHandler`), and `propagate=False` so it stays independent
  of whatever logging the importing script configures. It returns the formatted message, so the idiom
  `assert cond, self.log('error', '...')` records the message exactly when the assertion trips (Python
  only evaluates the assert message on failure).
- Telegram is deliberately **not** wired into `log()` — nothing is sent until `send_logs()` is called
  explicitly, which batches everything collected into one message (errors first, each prefixed with its
  level). Each distinct message is only ever sent once: it is hashed and checked/recorded against
  `config.nextcloud_dir/automatization-problems.json`, the central record of what is wrong with the
  data: `{file_id: {last_update, info, warning, error}}`. A message already in the record was reported before and
  is not sent again, unless `send_logs(force=True)`. Info is recorded but never sent.
- `copy_to_flstorage(remove=False)` copies the recording + all sidecars (+ BrainVision companions) to
  `config.data_dir/{lab_id}/{subj_id}/`, verifying each copy by MD5 before optionally deleting the
  source — copy-then-verify-then-delete, so a failure partway through never loses data.
- `create_report(open_browser=False)` is a thin wrapper calling `create_report.create_report(self)`
  (local import to avoid a circular import, since `create_report.py` imports `data_checks`).
- Trigger/annotation validation (module-level, used by `verify_sidecars`/`create_report`):
  `log_to_triggers()` parses a stimulation-PC log file into a DataFrame of expected trigger codes, and
  `check_annotations_to_logfiles()` diffs that against the annotations actually embedded in the raw
  recording (count, per-code count, and order). There are **two log file generations** — newer logs
  write literal `TRIGGER N` lines (`_extract_triggers_TRIGGER`); older "legacy" logs don't, so the
  trigger code has to be reconstructed from the event name per condition
  (`_extract_triggers_sleep_legacy` / `_extract_triggers_sart_legacy`), using the same code tables as
  `config.trigger_map_sart` / `config.trigger_map_sleep`.

### Per-lab hardware differences

Recordings have **no digitized electrode positions** and channel naming/typing is lab-specific
hardware, handled in two places rather than one shared table:

- `data_loading.load_raw(file, lab_id)` hardcodes per-lab channel-type mappings (eeg/eog/emg/misc/stim)
  and the reference channels, branching on `lab_id` (currently `C03`, `C06`, `C14`; `configs/` holds an
  earlier, now-superseded attempt at externalizing this per lab).
- `utils.map_to_standard_montage()` / `make_montage()` recover approximate 3-D positions post hoc by
  string-matching channel names (stripping `EEG`/`HPEEG` prefixes, bipolar `-reference` suffixes, old
  10-20 aliases like `T3`→`T7`) against MNE's `standard_1005` montage — used by `create_report.py` to
  lay out the interactive head topomap.

### `create_report.py`

Builds a single self-contained HTML file (`mne.Report`) per recording: PSD/butterfly overview, the
`data_checks` log-file cross-check, trigger event counts, and an interactive SVG head topomap where
clicking a channel swaps in its pre-rendered spectrogram. Spectrograms are rendered in parallel via
`joblib.Parallel` — `_render_specgram` is kept at module level and re-imports `matplotlib`/sets the
`Agg` backend inside the worker, since matplotlib does not tolerate a shared backend across processes.

### `overview.py`

`XLSXOverview` maintains `config.nextcloud_dir/overview.xlsx`, one sheet per lab plus a machine-owned
`summary` sheet kept first. All writes go through `openpyxl` at the individual-cell level (never
whole-sheet rewrites) because the file is hand-edited by lab staff too, and formatting/extra
columns/sheets must survive round-trips.

### `telegram_utils.py`

Thin wrapper over the Telegram Bot HTTP API (`send_message`, `notify_errors` decorator). Credentials
(`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID`) live in `env.py`, which is committed once as a template and
then made local-only via `git update-index --skip-worktree env.py`.

### Other scripts

`annotate_jp_sart.py`, `annotate_jp_sleepstim.py`, `annotate_C14_sart.py` are earlier one-off,
per-lab, per-recording annotation scripts (hardcoded file paths) — superseded by `data_checks.py` +
`data_loading.py` but kept around for reference. `classes.py` is an empty scratch file (imports only,
untracked) — nothing depends on it.
