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


#%% checks

if not nextcloud_dir.exists():
    warnings.warn(f"nextcloud dir from config does not exist: {nextcloud_dir}")

if cache_dir is None:
    warnings.warn(f"no cache_dir set in config.py for {user}@{platform.node()}, "
                  "results will not be cached")
