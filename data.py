#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 16:58:46 2026

some preliminary functions to load data

@author: simon.kern
"""
import mne

def load_raw(file, labid):
    """load a mne.raw and set reference and channel types"""

    if labid=='C06':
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
        raw.set_channel_types(mapping)
        raw.set_eeg_reference(eeg_reference)
        return raw

    else:
        raise NotImplemented(f'only preliminary analysis, not implemented for {labid=}')
