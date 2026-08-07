#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 20:40:52 2026

@author: simon.kern
"""
import numpy as np
import mne
import pandas as pd
import scipy

import data
import config


file = f'{config.datadir}/C06/000_pilot_data/STIM/BCG3BF/C06_BCG3BF.edf'
raw = data.load_raw(file, labid='C06')

matfile = f'{config.datadir}/C06/000_pilot_data/STIM/BCG3BF/C06_BCG3BF_sleepstim.mat'
stim = scipy.io.loadmat(matfile)

logfile =  f'{config.datadir}/C06/000_pilot_data/STIM/BCG3BF/C06_BCG3BF_sleepstim_logfile_261118-131121.log'
with open(logfile, 'r') as f:
    log = f.readlines()

mne.find_events(raw, min_duration=3/raw.info['sfreq'])

data = raw.get_data('trigger')
trig_data = np.convolve(data[0], np.ones(25))

start = 6411
events = mne.find_events(raw, 'trigger', min_duration=20/raw.info['sfreq'])

#%% build a list of expected triggers
trig_exp = []
name_exp = []
for line in log:
    if not line.startswith('['): continue
    time, name = line[1:].strip().split('] ', 1)
    time = float(time)
    if name.startswith('TRIGGER'):
        name_exp += [name]
        continue
    if 'START ' in name:
        continue
    if 'STIMVOL' in name:
        continue
    if 'END' in name:
        continue
    trig_exp += [[time, name]]
len(trig_exp)

assert len(trig_exp)==len(events), f'{len(events)=} != {len(trig_exp)=}'

#%% create annotations
sfreq = raw.info['sfreq']

raw2 = raw.copy()
offset_smp = events[0][0]
offset_t = trig_exp[0][0]
offset_diff = offset_t - offset_smp/sfreq

for i, (time, name) in enumerate(trig_exp):
    event = events[i]
    smp = events[i][0] - offset_smp
    t = time - offset_t
    assert (diff:=abs(t- smp/sfreq))< 0.25, f'offset too high! {diff=:.3f} {name}'

    raw2.annotations.append(events[i][0]/sfreq - raw.first_samp, 0, f'{i} {name}')
    print (t , smp/sfreq)


x = raw2.plot(picks='DC04', duration=20)


raw2.save(file[:-3] + '_annotated.fif')

mne.export.export_raw(file[:-3] + '_annotated.edf', raw)
