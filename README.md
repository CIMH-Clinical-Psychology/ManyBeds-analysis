# -ManyBeds-analysis
Python code for the analysis of ManyBeds

## The automatization

`automatization.py` runs every hour. It looks for new recordings that the labs
uploaded, checks them, and copies the good ones to the permanent storage.

```
Nextcloud                                 flstorage
C05/Upload/C05_A2G15X_SLEEP.vhdr   ---->  C05/A2G15X/C05_A2G15X_SLEEP.vhdr
           C05_A2G15X_SLEEP.log                     C05_A2G15X_SLEEP.log
           ...                                      C05_A2G15X_SLEEP_annot.fif
```

Each recording becomes a `data_checks.RawRecording`, which runs these checks
in this order. A check that cannot pass its result on stops the ones after it:

| check | what it wants |
| --- | --- |
| `check_not_copied_yet` | the recording is not in the permanent storage already |
| `check_eeg_file` | mne can load the file, and a VHDR has its companions |
| `check_channels_present` | the minimum setup of the protocol (see `config.py`) |
| `check_sidecars` | the expected number of .log and .mat files |
| `check_logfiles` | the log file holds the sounds of the anticlust file |
| `check_annotations` | the triggers of the recording match the log file |

`check_annotations` also writes the triggers next to the recording as
`*_annot.fif`, so that later steps do not have to read the log files again.

### Where the results go

- **`automatization.log`** in the Nextcloud root: every check of every
  recording, with a time. Rotates at 5 MB.
- **`automatization-problems.json`** in the Nextcloud root: the central record
  of what is wrong with the data, as
  `{"C05/A2G15X": {"last_update": ..., "info": [...], "warning": [...],
  "error": [...]}}`.
- **Telegram**: the errors and warnings of a recording, sent by `send_logs()`.
  A message that is in `automatization-problems.json` was reported before and
  is **not** sent a second time. **Delete the file to send everything again.**
- **`<recording>.html`** next to the recording: the data report, with the
  spectrogram of every channel, the impedances if the format has them, and
  what the checks found.

### Running it

`automatization.py` is written as Spyder cells and is **work in progress**: it
stops at a placeholder after the check loop, so run it cell by cell. To check
one recording by hand:

```python
import data_checks
rec = data_checks.RawRecording('.../C05_A2G15X_SLEEP.vhdr')  # runs the checks
print(rec)                 # RawRecording(C05/A2G15X - SLEEP - all tests passed)
print(rec.logs['error'])   # what went wrong
rec.create_report()        # the html report
rec.send_logs()            # telegram + the problems record
rec.copy_to_flstorage()    # only when the checks passed
```
