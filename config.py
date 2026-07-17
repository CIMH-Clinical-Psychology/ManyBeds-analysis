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

#placeholder until i come up with a better config structure
nextcloud_dir = Path('/zi/home/simon.kern/zi_nextcloud/Projects/2025.08 ManyBeds/ManyBedsLabs/')
data_dir = Path('/zi/flstorage/group_klips/data/data/manybeds_data/raw_eeg_data/')


def get_config(labid):
    """create a config object for a specific lab"""
    assert labid.startswith('C') and len(labid)==3

    lab_config = Path(__file__).absolute().parent / 'configs' / f'{labid}_config.py'
    assert lab_config.is_file()
    exec(str(lab_config))

    var = runpy.run_path(lab_config)

    cfg = Namespace()

    cfg.eeg_reference = var.eeg_reference
    return cfg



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
