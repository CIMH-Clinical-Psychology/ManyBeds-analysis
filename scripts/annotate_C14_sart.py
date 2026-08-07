#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 09:27:37 2026

@author: simon.kern
"""

import numpy as np
import mne
import pandas as pd
import scipy

import data
import config
file = f'{config.datadir}/C14/SART/C14_0Y32XN/with_montage/C14_0Y32XN_2026-05-19_12-33-21_Segment_1.edf'
raw = data.load_raw(file, labid='C14')

# matfile = f'{config.datadir}/C06/000_pilot_data/DEFAULT/C06_default_sleepstim.mat'
# stim = scipy.io.loadmat(matfile)
logfile =  f'{config.datadir}/C14/SART/C14_0Y32XN/with_montage/C14_0Y32XN_SART_logfile_262919-132932.log'
with open(logfile, 'r') as f:
    log = f.readlines()
#%% build a list of expected triggers

trig_exp = []
for line in log:
    if not line.startswith('['): continue
    time, name = line[1:].strip().split('] ', 1)
    time = float(time)
    if any ([name.startswith(x) for x in ['START ','END' ,'STIMVOL', 'Trial ', 'NO STIM',
                                 'MISSED', 'MASK']]):
        continue

    trig_exp += [[time, name]]
len(trig_exp)

#%% check annotations (if present)


if hasattr(raw, 'annotations'):

    annotations = [annot for annot in raw.annotations if not annot['description']=='Impedance']
    assert all ([x['description'].startswith('EventCode') for x in annotations])

    for annot in annotations:
        assert (name:=annot['description']).startswith('EventCode')
        annot['value'] = int(name.split(' ')[1])

    assert annotations[0]['value']>=250
    annotations = annotations[1:]  # skip start annotation

    offset_annot = annotations[0]['onset']
    offset_logs  = trig_exp[0][0]

    annot_triggers = [config.sart_trigger_map[(z:=x)['value']] for x in annotations]
    asd
    # for annot in annotations:

    u, c = np.unique(annot_triggers, return_counts=True)


    for i, (time, name) in enumerate(trig_exp):
        if name.startswith('NON-TARGET'):
            trigger = 32
        elif name.startswith('TARGET'):
            trigger = 33
        else:
            raise Exception (f'unknown {name=}')
        annot = annotations[i]
        onset_t = time - offset_logs
        onset_a = annot['onset'] - offset_annot
        assert (diff:=abs(onset_t - onset_a))< 1, f'offset too high! {diff=:.3f} {name}'
        assert trigger==annot['value'], f'wrong value: log {trigger} != {annot["value"]} (annot)'
        print(f'MATCH: {time=} {trigger=}')



#%% try via events
if 'DC04' in raw.ch_names:
    mne.find_events(raw, min_duration=3/raw.info['sfreq'], stim_channel='DC04')

    data = raw.get_data('DC04')
    trig_data = np.convolve(data[0], np.ones(25))

    # start = 6411
    events = mne.find_events(raw, min_duration=3/raw.info['sfreq'])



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
