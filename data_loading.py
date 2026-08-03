#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 16:58:46 2026

some preliminary functions to load data

@author: simon.kern
"""
import mne
import warnings
from joblib import Memory
from meg_utils import misc

import config

# Memory(None) simply does not cache anything, so a machine that has no
# cache_dir in the config still works, it just always reloads
memory = Memory(config.cache_dir, verbose=0)

@misc.filecache('file', memory=memory)
def load_raw(file, lab_id):
    """load a mne.raw and set reference and channel types

    cached on disk, keyed on the state of `file`: if the recording on disk
    changes, the cached raw is discarded (see meg_utils.misc.filecache)"""

    if lab_id=='C03':
        name = 'Greenville'
        eeg_reference = ['A1', 'A2']

        channel_types = {'eeg': ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
                                  'O1', 'O2', 'F7', 'T3', 'T5', 'T6', 'Fz', 'Cz', 'Pz',
                                  'E', 'A1', 'A2'],
                         'eog': ['UEOG', 'DEOG', 'LEOG', 'REOG'],
                         'emg': ['Chin1', 'Chin2']}
        mapping = {ch:typ for typ, channels in channel_types.items() for ch in channels}

        raw = mne.io.read_raw(file, preload=True)
        for ch in raw.ch_names:
            if not ch in mapping:
                print(f'{ch=} not in mapping')
        raw.set_channel_types({ch:typ for ch, typ in mapping.items() if ch in raw.ch_names})
        raw.set_eeg_reference(eeg_reference)
        return raw

    if lab_id=='C06':
        name = 'Japan'
        location = 'XYZ'
        eeg_reference = ['A1', 'A2']
        channel_types = {'eeg': ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
                                  'O1', 'O2', 'F7', 'T3', 'T5', 'T6', 'Fz', 'Cz', 'Pz',
                                  'E', 'A1', 'A2'],
                         'misc': ['X1', 'X3', 'X4', 'X5'],
                         'stim': ['DC04', 'DC05', 'DC06'],
                         'syst': ['EEG Mark1','EEG Mark2', 'Events/Markers']}
        mapping = {ch:typ for typ, channels in channel_types.items() for ch in channels}

        raw = mne.io.read_raw(file, preload=True)
        for ch in raw.ch_names:
            if not ch in mapping:
                print(f'{ch=} not in mapping')
        raw.set_channel_types({ch:typ for ch, typ in mapping.items() if ch in raw.ch_names})
        raw.set_eeg_reference(eeg_reference)
        return raw

    if lab_id=='C14':
        name = 'Japan'
        location = 'XYZ'
        # eeg_reference = ['A1', 'A2']
        channel_types = {'eeg': ['EEG Fpz-M2', 'EEG F3-M2', 'EEG Fz-M2',
                                 'EEG F4-M1', 'EEG M1-CPz', 'EEG C3-M2',
                                 'EEG Cz-M2', 'EEG C4-M1', 'EEG M2-CPz',
                                 'EEG P3-M2', 'EEG Pz-M2', 'EEG P4-M1',
                                 'EEG O1-M2', 'EEG O2-M1', 'EEG EOG-M2',
                                 'EEG Oz-M2', 'EEG BIP8-X'],
                         'eog': ['EEG EOG-M2'],
                         # 'stim': ['DC04', 'DC05', 'DC06'],
                         # 'syst': ['EEG Mark1','EEG Mark2', 'Events/Markers']
                         }
        mapping = {ch:typ for typ, channels in channel_types.items() for ch in channels}

        raw = mne.io.read_raw(file, preload=True)
        for ch in raw.ch_names:
            if not ch in mapping:
                print(f'{ch=} not in mapping')
        raw.set_channel_types({ch:typ for ch, typ in mapping.items() if ch in raw.ch_names})
        # raw.set_eeg_reference(eeg_reference)
        return raw

    else:

        warnings.warn(f'only preliminary analysis, not implemented for {lab_id=}. will try loading')
        raw = mne.io.read_raw(file, preload=True)
        return raw
