#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 09:01:58 2026

This script is called every hour and the central hub of the automatization.
It is still work in progress: it is written as Spyder cells and stops at a
placeholder after the check loop, so run it cell by cell.

It does the following

1. find the recordings that the labs uploaded to their Nextcloud folder
2. run the checks of data_checks.RawRecording on each of them
3. write the triggers next to the recording as a *_annot.fif sidecar, and
   an HTML report of what the checks found
4. report the problems, to telegram and to automatization-problems.json
5. copy the recording and all its sidecars to the raw data storage on
   flstorage, and verify every copy with its MD5

The recordings themselves are NOT changed here. They are copied byte for
byte, in the format that the lab sent them in. Everything that we find out
about a recording goes into a sidecar file next to it.

Input: any raw file we get sent, plus its log and mat files
Output: the same files on flstorage, plus the annotations and the report

Output file structure:
    C01
    |--PILOT                          # pilot data
    |--XHG23S                         # participant folder
       |--C01_XHG23S_SLEEP.vhdr       # the recording, as the lab sent it
       |--C01_XHG23S_SLEEP.eeg        # its companions, for brainvision
       |--C01_XHG23S_SLEEP.vmrk
       |--C01_XHG23S_SLEEP.log        # log file of the stimulation PC
       |--C01_XHG23S_SLEEP_annot.fif  # the triggers, as mne annotations
       |--C01_XHG23S_SLEEP.html       # the data report
       |--C01_XHG23S_SART.edf         # another lab, another format
       |--C01_XHG23S_SART_1.log       # a SART has two log files
       |--C01_XHG23S_SART_2.log
       |--C01_XHG23S_SART_1.mat       # and two MATLAB output files
       |--C01_XHG23S_SART_2.mat
       |--C01_XHG23S_SART_annot.fif
       |--C01_XHG23S_SART.html

NOT done here, this comes later in the preprocessing:
    - combine multi-part recordings (currently needs to be done manually)
    - embed the annotations into the recording itself
    - harmonize channel names to shared convention
    - convert to one shared format (EDF/BIDS)
    - referencering
    - filtering
    - preprocessing
"""
import os
import time
import getpass
import socket
import tempfile
import utils
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from meg_utils import misc
import config
import shutil
import telegram_utils
import json
import logging
from filelock import FileLock, Timeout
from tqdm import tqdm
import data_checks
import overview

def is_older_than(file, minutes):
    age = time.time() - Path(file).stat().st_mtime
    if age < minutes*60:
        logger.info(f'{file} was uploaded {age//60} min ago, ignore for now, still uploading?')
        return False
    return True

# from here on, any exception that nobody catches is forwarded to telegram,
telegram_utils.enable_forward_exceptions(context='automatization.py')
# log to the same file as the data_checks
logger = data_checks.logger

# SETTINGS
log_file = config.nextcloud_dir / 'automatization.log'
problems_file = config.nextcloud_dir / 'automatization-problems.json'
lock_file = Path(tempfile.gettempdir()) / f'manybeds-automatization-{getpass.getuser()}.lock'
lock_holder_file = lock_file.with_suffix('.info')

min_quiet_minutes = 30  # skip recordings younger than this, might not be fully uploaded

#%%#### only ever one run at a time

# lock file so the script is never run twice accidentially.
lock = FileLock(lock_file, timeout=0)
try:
    lock.acquire()
except Timeout:
    holder = lock_holder_file.read_text() if lock_holder_file.exists() else '?'
    raise RuntimeError(f'automatization is already running ({holder}), '
                       f'aborting this run. lock: {lock_file}') from None

# who we are, so the next run that finds the lock taken can say who has it
lock_holder_file.write_text(f'pid {os.getpid()} on {socket.gethostname()}, '
                            f'started {time.strftime("%Y-%m-%d %H:%M:%S")}')

#%%#### check for new data in Nextcloud

# scan all EEG files in the folder
# for now, we do not accept NIHON .eeg files - they clash with brainvision
# .eeg files - if any lab uses Nihon system, we need to change that
eeg_files = misc.list_files(config.nextcloud_dir, patterns='C??/Upload/*',
                            exts=['vhdr', 'fif', 'edf', 'bdf'], as_path=True)
# however, ignore annotations files, which unfortunately also have .FIF
eeg_files = [x for x in eeg_files if not x.name.endswith('_annot.fif')]

# ignore younger files, as they might still be in process of uploading
eeg_files = [f for f in eeg_files if is_older_than(f, min_quiet_minutes)]

# files that we reported on before will not be sent to telegram a second
# time, so say how many of them there are, and how to start over
problems = utils.load_json(problems_file, default={})
n_known = len([levels for levels in problems.values()
               if levels.get('error') or levels.get('warning')])

msg = f'{len(eeg_files)} EEG file(s) in Nextcloud. Running checks.'
if n_known:
    msg += (f' {n_known} file(s) have previously reported issues. '
            f'Remove {problems_file.name} to reset telegram messages.')

# a run without any file is not worth a sound on the phone
# telegram_utils.send_message(msg, notify=bool(eeg_files))

errors = []
copied = []   # recordings that made it to permanent storage, for the summary
for i, file in enumerate(eeg_files):
    # input('press enter to continue')

    print('#' * 40, flush=True)
    # try:
    rec = data_checks.RawRecording(file)

    # run checks
    rec.run_checks()
    continue
    # send a short notification via telegram
    rec.send_logs()

    if not rec.verified:
        continue

    # if all the checks passed: copy to flstorage
    # disabled for local testing. Only count it as copied once the copy
    # returned, so the summary never claims a file that did not make it
    # rec.copy_to_flstorage(remove=True)
    # copied += [file.name]

    # next, create the report for manual flagging and overview
    # save a copy of the report in the nextcloud for a HTML overview
    report_file = rec.create_report(open_browser=False)
    shutil.copy2(report_file, config.report_dir / report_file.name)

overview.create_overview_html()

# what actually reached permanent storage this run.
telegram_utils.send_message('\n'.join(copied) if copied else '(nothing)',
                            title=f'Finished data scan. Updated overview.html. Copied {len(copied)} '
                                  f'new recording(s):',
                            notify=bool(copied))

#%%#### report any recordings still left in the Upload folders
# once the automatization actually moves processed files out of the Upload
# folders, this will only report files that failed processing. for now,
# since moving is not yet implemented, this reports everything found.

def warn_leftover_files(nextcloud_dir):
    """scan the nextcloud dir again and send a telegram warning listing
    all files that are still left in the Upload folders

    The pattern must be 'Upload/**/*' and NOT 'Upload/*' with recursive=True:
    misc.list_files implements recursive by putting the '**/' in *front* of
    the pattern, which looks for an 'Upload' folder at any depth instead of
    for files at any depth inside it. Subfolders would stay invisible, which
    is the worst thing that can happen here - a lab that uploads a folder
    instead of loose files (C16 did) is then data that nobody ever sees."""
    leftover = misc.list_files(nextcloud_dir, patterns='C??/Upload/**/*',
                               as_path=True)
    if leftover:
        # relative to the nextcloud dir, else every line repeats the same
        # long absolute path. sorted() needs str, a Path does not join
        names = sorted([str(f.relative_to(nextcloud_dir)) for f in leftover])
        msg = f'{len(leftover)} files remainig in Upload folders:\n' + \
              '\n'.join(names)
        logger.warning(msg)
        telegram_utils.send_message(msg)
    return leftover

warn_leftover_files(config.nextcloud_dir)

#%%#### done, hand the lock back

# not strictly needed - the kernel drops the flock when the process ends -
# but in Spyder the process stays alive between runs, so without this the
# next run of the same session would find the lock taken by itself
telegram_utils.disable_forward_exceptions()
lock_holder_file.unlink(missing_ok=True)
lock.release()
