# -*- coding: utf-8 -*-

"""
Created on Tue Apr 21 16:26:24 2026

@author: simon.kern
"""

import os
from pathlib import Path
import runpy
from argparse import Namespace

#placeholder until i come up with a better config structure
datadir = '/zi/flstorage/group_klips/data/data/manybeds_data/eeg_data/'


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


trigger = {}
