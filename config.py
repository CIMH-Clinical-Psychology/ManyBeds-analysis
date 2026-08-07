# -*- coding: utf-8 -*-

"""
Created on Tue Apr 21 16:26:24 2026

@author: simon.kern
"""

import os
from pathlib import Path
import runpy
from argparse import Namespace
import re
import getpass
import warnings
import platform

HOME = Path.home()
user = getpass.getuser().lower()

# where joblib caches results. None means no caching at all, so a machine
# that is not listed below still works, just without a cache
cache_dir = None

if platform.node().startswith('zislrds'):
    # cluster/VM
    nextcloud_dir = Path(f'{HOME}/zi_nextcloud/Projects/2025.08 ManyBeds/ManyBedsLabs/')
    data_dir = Path('/zi/flstorage/group_klips/data/data/manybeds_data/raw_eeg_data/')
    cache_dir = f'{HOME}/.joblib-manybeds/'

elif user=='simon.kern':
    # laptop
    nextcloud_dir = Path(f'{HOME}/ZI-Cloud/Projects/2025.08 ManyBeds/ManyBedsLabs/')
    data_dir = Path('W:/group_klips/data/data/manybeds_data/raw_eeg_data/')
    cache_dir = f'{HOME}/.joblib-manybeds/'

elif user=='simon' and platform.node()=='simon-KUBUNTU':
    # workstation
    nextcloud_dir = Path(f'{HOME}/zi_nextcloud/Projects/2025.08 ManyBeds/ManyBedsLabs/')
    data_dir = None
    cache_dir = f'{HOME}/.joblib-manybeds/'


trigger_map_sart = {32: 'non-target digit',
                    33: 'target digit',
                    64: 'keypress',
                    254: 'experiment start',
                    255: 'experiment end',
                    6: 'break start',
                    7: 'break end',
                    16: 'probe',
                    227: 'sound control',
                    } \
                    | {17+i: f'probe response {i}' for i in range(5)} \
                     | {128+i: f'sound {i}' for i in range(1, 52)}

trigger_map_sleep = {254: 'experiment start',
                     255: 'experiment end',
                     6: 'stim start',
                     7: 'stim stop',
                     8: 'background started',
                     9: 'background stopped',
                     10: 'test sound played',
                     227: 'sound control',
                     } \
                     | {128+i: f'sound {i}' for i in range(1, 52)}


#%% minimum EEG setup, from the study protocol 1.6, section 2 "Equipment":
# "EEG setup channels minimum: F3, F4, Fz, C3, C4, Cz, P3, P4, Pz, 2 EOG
#  (horizontal + vertical), 1 chin EMG, both mastoids as reference, plus
#  optional additional channels" and "EEG sampling rate of 512 Hz"

required_eeg = ['F3', 'F4', 'Fz', 'C3', 'C4', 'Cz', 'P3', 'P4', 'Pz']
required_eog = 2   # horizontal + vertical
required_emg = 1   # chin
required_sfreq = 500

# the labs name the mastoids differently, one of each side must be there
mastoids_left = {'M1', 'A1', 'TP9'}
mastoids_right = {'M2', 'A2', 'TP10'}

# impedance limits, protocol 3.3.2: passive electrodes < 10 kOhm (target 5),
# active electrodes < 50 kOhm (target 25). We cannot tell from the recording
# which of the two a lab uses, so the report marks both limits
max_impedance_passive = 10  # kOhm
max_impedance_active = 50   # kOhm

# shortest recording we believe, in minutes. The sleep opportunity window is
# a strict 90 minutes (3.3.4), and the SART is ~2 min training + 2 min
# on-task + 3 rounds of sounds (~15 min, 3.3.6). Both are lower bounds: a
# shorter recording was aborted, or is only a part of the session
min_duration = {'SLEEP': 90, 'SART': 20}

trigger_setup = {'C03': 'annotations',
                 'C04': 'annotations',
                 'C06': 'single-value',
                 'C08': 'annotations',
                 'C16': 'single-value'}

#%% checks

assert 'nextcloud_dir' in locals(), 'must define nextcloud_dir in config.py'

nextcloud_dir = Path(nextcloud_dir)
report_dir = nextcloud_dir / 'reports'
report_dir.mkdir(exist_ok=True)

if data_dir is not None:
    data_dir = Path(data_dir)

if not nextcloud_dir.exists():
    warnings.warn(f"nextcloud dir from config does not exist: {nextcloud_dir}")

if cache_dir is None:
    warnings.warn(f"no cache_dir set in config.py for {user}@{platform.node()}, "
                  "results will not be cached")
else:
    cache_dir = Path(cache_dir)
    os.environ['JOBLIB_CACHEDIR'] = str(cache_dir)
