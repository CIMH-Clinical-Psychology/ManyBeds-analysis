#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 09:01:58 2026

This script is called every hour and the central hub of the automatization.

It will do the following

1. Check if any labs have uploaded new data
2. Check roughly if this is a file we expect and do not have yet
3. Copy data to the raw data storage on flstorage
4. Convert raw data to BIDS format (?)
Input: Any raw file we get sent plus log files
Output: EDF file with triggers as annotations and as much info retained

Output file structure:
    C01
    |--PILOT     # pilot data
    |--XHG23S    # participant folder
       |--C01_XHG23S_SLEEP.edf    # single EDF file
       |--C01_XHG23S_SLEEP.log    # log file
       |--C01_XHG23S_SLEEP.mat    # MATLAB output file
       |--C01_XHG23S_SLEEP.json   # sidecar file with misc info
       |--C01_XHG23S_SART.edf     # single EDF file
       |--C01_XHG23S_SART.log     # log file
       |--C01_XHG23S_SART.mat     # MATLAB output file
       |--C01_XHG23S_SART.json    # sidecar file with misc info

The following operations will be done:
    - combine multi-part recordings
    - read event markers and embed as annotations
    - read trigger channels and embed as annotations
    - convert single-trigger-channel to annotations
    - harmonize channel names to shared convention

Data will be kept as original as possible.
NOT performed:
    - referencering
    - filtering
    - checking data
    - preprocessing
"""
import os
import time
import utils
from pathlib import Path
import numpy as np
import pandas as pd
import mne
from meg_utils import misc
import config
import telegram_utils
import json
import logging
from tqdm import tqdm
import data_checks


log_file = config.nextcloud_dir / 'automatization.log'
problems_file = config.nextcloud_dir / 'automatization_problems.json'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

#%%#### check for new data in Nextcloud


# scan all EEG files in the folder
# for now, we do not accept NIHON .eeg files - they clash with brainvision
# .eeg files - if any lab uses Nihon system, we need to change that
eeg_files = misc.list_files(config.nextcloud_dir, patterns='C??/Upload/*',
                            exts=['vhdr', 'fif', 'edf', 'bdf'],
                            as_path=True)

for file in eeg_files:
    res = data_checks.RawRecording(file)
    asdf
asd

#%%#### copy files to permanent raw data storage
# now we have a list of all new uploaded files in new_files
# next we need to copy them to our raw_data storage

# group the new files by the lab folder they were uploaded to
new_files_per_lab = {}
for file in new_files:
    new_files_per_lab.setdefault(file.parents[1].name, []).append(file)

# check only labs that have new files
for lab_id, files in new_files_per_lab.items():

    # load csv file with conditions
    df = pd.read_csv(config.nextcloud_dir / lab_id / f'{lab_id}_export.csv')
    df = df.set_index('participant_id')

    # next, extract all IDs from the files. Forward any files that do not
    # have a clear ID
    ids = set()
    for file in files:
        if not file.name.startswith(lab_id + '_'):
            # TODO forward error
            logging.warning(f'{file=} does not start with {lab_id=}!')
            continue
        subj_id = file.stem.split('_')[1]

        assert subj_id in df.index, f'{subj_id} not found in {lab_id}_export.csv!'

        subj_data = df.loc[subj_id]

        condition = subj_data.exp_condition
        exp_status = subj_data.exp_status

        assert exp_status == 'completed auditory recognition', f'[{lab_id}/{subj_id}] {exp_status=} != "completed auditory recognition"'

    # next comes a heuristic for the files that are in the folder
    # for file in files:

#%%#### report any recordings still left in the Upload folders
# once the automatization actually moves processed files out of the Upload
# folders, this will only report files that failed processing. for now,
# since moving is not yet implemented, this reports everything found.

def warn_leftover_files(nextcloud_dir):
    """scan the nextcloud dir again and send a telegram warning listing
    all EEG recording files that are still left in the Upload folders"""
    leftover = _scan_nextcloud(nextcloud_dir)
    if leftover:
        msg = f'{len(leftover)} files still left in Upload folders:\n' + \
              '\n'.join(sorted(leftover))
        logger.warning(msg)
        telegram_utils.send_message(msg)
    return leftover

warn_leftover_files(config.nextcloud_dir)
