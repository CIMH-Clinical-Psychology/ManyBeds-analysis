#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 16:13:39 2026

@author: simon.kern
"""


labid = 'C06'
name = 'Japan'
location = 'XYZ'

eeg_reference = ['A1', 'A2']

channel_types = {'eeg': ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
                          'O1', 'O2', 'F7', 'T3', 'T5', 'T6', 'Fz', 'Cz', 'Pz',
                          'E', 'A1', 'A2'],
                 'misc': ['X1', 'X3', 'X4', 'X5'],
                 'stim': ['DC04', 'DC05', 'DC06'],
                 'syst': ['EEG Mark1','EEG Mark2', 'Events/Markers']}
