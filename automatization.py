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
import numpy as np
import pandas as pd
import mne
from meg_utils import misc
import config
import json
import logging

#%%#### check for new data in Nextcloud

# save all files and hashes here to check for new files
hash_file = config.nextcloud_dir / '.files-hashes.json'
log_file = config.nextcloud_dir / 'automatization.log'
problems_file = config.nextcloud_dir / 'automatization_problems.json'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
    handlers=[logging.FileHandler(log_file), logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

if os.path.exists(hash_file):
    with open(hash_file, 'r') as f:
        hashes = json.load(f)
else:
    hashes = {}

lab_folders = misc.list_files(config.nextcloud_dir, only_folders=True, patterns='C*',
                       as_path=True)
logger.info(f'found {len(lab_folders)} labs in {config.nextcloud_dir}')

new_files = {}

for folder in lab_folders:
    lab_id = folder.name
    assert len(lab_id)==3, f'{folder=} does not seem to be a proper lab folder? please check {config.nextcloud_dir=}'
    upload_dir = folder / 'Upload'

    if not upload_dir.is_dir():
        logger.warning(f'Upload dir not found for {lab_id=}: {upload_dir=}')
        continue

    files = misc.list_files(upload_dir, as_path=True)

    new_files_lab = []

    for file in files:
        file_id = folder.name + '/' + file.name
        file_hash = misc.hash_file(file)

        if not file_id in hashes:
            # we have a new file, yay!
            new_files_lab += [file]
            hashes[file_id] = file_hash

        elif hashes[file_id] == file_hash:
            # we have an old file, ignore, this has been reported before
            continue
        else: # hash matches, we already know about this file
            # hash mismatch, oh no!
            #TODO: raise exception/forward to telegream
            continue
    if new_files_lab:
        new_files[lab_id] = new_files_lab

#%%#### copy files to permanent raw data storage
# now we have a list of all new uploaded files in new_files
# next we need to copy them to our raw_data storage

# check only labs that have new files
for lab_id, files in new_files.items():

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
