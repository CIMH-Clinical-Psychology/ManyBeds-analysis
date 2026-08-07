#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 21 16:58:46 2026

some preliminary functions to load data

@author: simon.kern
"""
import re
import mne
import warnings
from pathlib import Path
from joblib import Memory
from meg_utils import misc
from functools import wraps
import config

# Memory(None) simply does not cache anything, so a machine that has no
# cache_dir in the config still works, it just always reloads
memory = Memory(config.cache_dir, verbose=0)

def suppress_mne_warnings(level="ERROR"):
    """Decorator to temporarily set MNE logging level and suppress WARNINGs.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with mne.use_log_level(level):
                return func(*args, **kwargs)
        return wrapper

    return decorator

def check_chs_against_mapping(raw, mapping, lab_id):
    """verify that every channel of a recording has a type in the lab mapping

    Every lab names its channels differently, so load_raw holds one mapping
    per lab. A channel that is not in it keeps whatever type MNE guessed from
    the file, which is almost always 'eeg' - so an EOG, EMG or trigger channel
    silently becomes EEG, and from there it goes into the reference, into the
    topography and into the channel checks of the report.

    Raises instead of warning, because the fix is always the same and always
    ours: add the channel to load_raw. RawRecording.check_eeg_file() catches
    it, so it ends up in the log and in the telegram message rather than
    stopping the run.

    Parameters
    ----------
    raw : mne.io.BaseRaw
        The recording that was just loaded.
    mapping : dict
        {channel_name: channel_type} of this lab.
    lab_id : str
        Only used to say which lab the message is about.

    Raises
    ------
    ValueError
        If any channel of the recording is missing from the mapping.
    """
    unmapped = [ch for ch in raw.ch_names if ch not in mapping]
    if not unmapped:
        return

    errors = [f'[{lab_id}] {len(unmapped)} channel(s) in the file have no type '
              f'in the mapping: {unmapped}. Please add them in data_loading.py']

    # the other direction is not an error - no lab records every channel every
    # time - but it is the quickest hint when one was renamed: 'trigger'
    # unmapped plus 'DC04' missing means it is the same channel, new name
    missing = [ch for ch in mapping if ch not in raw.ch_names]
    if missing:
        errors += [f'[{lab_id}] note: the mapping also names {missing}, which '
                   f'this file does not have. Renamed?']

    raise ValueError('\n'.join(errors))


@misc.filecache('file', memory=memory)
def _load_raw_mne(file,  **kwargs):
    if 'verbose' not in kwargs:  # default to not giving warnings/info
        kwargs['verbose'] = 'ERROR'
    return mne.io.read_raw(file, **kwargs)

@suppress_mne_warnings()
def load_raw(file, lab_id, load_unknown_labs=True):
    """load a mne.raw and set reference and channel types

    cached on disk, keyed on the state of `file`: if the recording on disk
    changes, the cached raw is discarded (see meg_utils.misc.filecache)"""
    raw = _load_raw_mne(file, preload=True, verbose=False)

    #### C03
    if lab_id=='C03':
        name = 'Greenville, SC'
        eeg_reference = ['A1', 'A2']

        channel_types = {'eeg': ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
                                  'O1', 'O2', 'F7', 'T3', 'T5', 'T6', 'Fz', 'Cz', 'Pz',
                                  'E', 'A1', 'A2'],
                         'eog': ['UEOG', 'DEOG', 'LEOG', 'REOG'],
                         'emg': ['Chin1', 'Chin2']}

    #### C04
    elif lab_id=='C04':
        name = 'Irvine, CA'

        eeg_reference = ['M1', 'M2']   # <- the mastoids of this lab
        channel_types = {'eeg': ['Fp1', 'Fpz', 'Fp2', 'F7', 'F3', 'Fz', 'F4', 'F8', 'FC5',
                                'FC1', 'FC2', 'FC6', 'M1', 'T7', 'C3', 'Cz', 'C4', 'T8',
                                'M2', 'CP5', 'CP1', 'CP2', 'CP6', 'P7', 'P3', 'Pz', 'P4',
                                'P8', 'POz', 'O1', 'O2', 'AF7', 'AF3', 'AF4', 'AF8', 'F5',
                                'F1', 'F2', 'F6', 'FC3', 'FCz', 'FC4', 'C5', 'C1', 'C2',
                                'C6', 'CP3', 'CP4', 'P5', 'P1', 'P2', 'P6', 'FT7', 'FT8',
                                'TP7', 'TP8', 'P03', 'PO3', 'PO4', 'P04', 'PO7', 'Oz'],
                         'eog': ['HEOG', 'VEOG'],
                         'emg': ['EMG'],
                         'ecg': ['EKG'],
                         'misc': [ 'mic', 'ACC3', 'ACC4', 'ACC5'],
        }

    #### C06
    elif lab_id=='C06':
        name = 'Fukuoka, Japan'
        eeg_reference = ['A1', 'A2']
        channel_types = {'eeg': ['Fp1', 'Fp2', 'F3', 'F4', 'C3', 'C4', 'P3', 'P4',
                                  'O1', 'O2', 'F7', 'T3', 'T5', 'T6', 'Fz', 'Cz', 'Pz',
                                  'E', 'A1', 'A2'],
                         'emg': ['Chin', 'LtLowJaw'],
                         'eog': ['EOG-L', 'EOG-R', 'EOG-D', 'EOG-U'],
                         'ecg': ['ECG'],
                         'misc': ['X1', 'X3', 'X4', 'X5'],
                         'stim': ['DC04', 'DC05', 'DC06', 'trigger'],
                         'syst': ['EEG Mark1','EEG Mark2', 'Events/Markers']}

    #### C08
    elif lab_id=='C08':
        name = 'Tübingen, Germany'
        eeg_reference = None   # <- the mastoids of this lab
        channel_types = {
            'eeg': ['Cz_1', 'C3_1', 'C4_1', 'Fz_1', 'F3_1', 'F4_1', 'Pz_1', 'P3_1', 'P4_1'],
            'eog': ['HEOG_1', 'HEOG_2', 'VEOG_1', 'VEOG_2'],
            'emg': ['EMG1_1', 'EMG2_1'],
        }

    #### C14
    elif lab_id=='C14':
        name = 'Dalian, China'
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

    #### C16
    elif lab_id=='C16':
        name = 'Tokyo, Japan'
        eeg_reference = None   # <- the mastoids of this lab
        channel_types = {
            'eeg': ['F3-A2', 'Fz-A2', 'F4-A1', 'C3-A2', 'Cz-A2', 'C4-A1',
                    'P3-A2', 'Pz-A2', 'P4-A1'],
            'eog': ['LhOG1-RhOG2', 'LvOG1-RvOG2'],
            'emg': ['EMG1-EMG2'],
            'ecg': ['ECG1-ECG2'],
            'stim': ['EXT'] # single-value setup?!
        }
    else:
        if load_unknown_labs:
            warnings.warn(f'only preliminary analysis, not implemented for {lab_id=}. will try loading')
            raw = _load_raw_mne(file, preload=True, verbose=False)
            return raw
        else:
            raise ValueError(f'No lab-specific configuration for {lab_id=}! '
                             'Please add in data_loading.py')

    raw.info['description'] = f'({name})' if isinstance(raw.info['description'], str) else f'{raw.info["description"]}-({name})'
    mapping = {ch:typ for typ, channels in channel_types.items() for ch in channels}
    check_chs_against_mapping(raw, mapping, lab_id)
    raw.set_channel_types({ch:typ for ch, typ in mapping.items() if ch in raw.ch_names})
    if eeg_reference is not None:
        raw.set_eeg_reference(eeg_reference)
    return raw

def describe_recording(file, max_minutes=10):
    """print everything needed to write the load_raw branch of a new lab

    Adding a lab means answering four questions, and this answers all of them
    from one file: what are the channels called, which of them are not EEG,
    what is the reference, and where do the triggers live. It ends with a
    channel_types skeleton that can be pasted into load_raw and corrected.

    Nothing here is guessed silently - every line says what it looked at, so
    a wrong guess is visible rather than baked into the config.

    Parameters
    ----------
    file : str or Path
        Any recording of the new lab.
    max_minutes : float
        How much data to read for the trigger analysis. The whole recording
        is not needed to tell a discrete channel from a continuous one, and a
        full overnight recording does not fit in memory comfortably.

    Returns
    -------
    mne.io.BaseRaw
        The recording, unmodified, in case you want to poke at it further.
    """
    import numpy as np
    import utils

    raw = mne.io.read_raw(file, preload=True, verbose='ERROR')
    sfreq = raw.info['sfreq']
    print(f'\n=== {Path(file).name} ===')
    print(f'{len(raw.ch_names)} channels, {raw.times[-1]/60:.1f} min at {sfreq:.0f} Hz '
          f'(protocol asks for >= {config.required_sfreq} Hz)')
    print(f'filters: {raw.info["highpass"]:.2f} - {raw.info["lowpass"]:.1f} Hz, '
          f'measured {raw.info.get("meas_date")}')

    # --- what the file already claims, before we override anything ---------
    types = dict(zip(raw.ch_names, raw.get_channel_types()))
    print(f'\n--- channels, and the type the reader guessed ---')
    print('  (everything guessed as "eeg" that is not EEG must be corrected)')
    for i, ch in enumerate(raw.ch_names):
        print(f'  {i:3} {ch:22} {types[ch]}')

    # --- which names we can put on a head ----------------------------------
    montage = utils.map_to_standard_montage(raw.ch_names)
    print(f'\n--- {len(montage)} channel(s) match a standard 10-05 position ---')
    print(f'  {montage}')
    if (unmatched := [c for c in raw.ch_names if c not in montage]):
        print(f'  no position (EOG/EMG/ECG/trigger/reference?): {unmatched}')
    tokens = {t.upper() for ch in raw.ch_names
              for t in re.split(r'[^A-Za-z0-9]+', ch) if t}
    for side, mastoids in [('left', config.mastoids_left),
                           ('right', config.mastoids_right)]:
        hit = mastoids & tokens
        print(f'  {side} mastoid: {sorted(hit) if hit else "NOT FOUND - what is the reference?"}')

    # --- where the triggers are: annotations, or a channel? ----------------
    print(f'\n--- annotations in the file ---')
    if len(raw.annotations):
        counts = {}
        for desc in raw.annotations.description:
            counts[str(desc)] = counts.get(str(desc), 0) + 1
        for desc, n in sorted(counts.items(), key=lambda x: -x[1])[:15]:
            print(f'  {n:6}x {desc}')
        print(f'  -> {len(raw.annotations)} in total. If these are the experiment '
              f'triggers, the lab is an "annotations" lab (infer_trigger_setup)')
    else:
        print('  none -> the triggers must be in a channel, see below')

    # A trigger line holds small whole numbers, an EEG channel holds volts.
    # Quantised EEG has few enough distinct values to look discrete, so count
    # distinct values only AFTER ruling those out. Two passes: a short slice
    # to find the candidates, then those few channels in full - a pulse can be
    # one sample long and sit anywhere, so a window would miss it entirely
    stop = min(raw.n_times, int(min(max_minutes, 0.5) * 60 * sfreq))
    start = min(raw.n_times - stop, int(0.2 * raw.n_times))
    probe = raw.get_data(start=start, stop=start + stop)
    candidates = [ch for ch, row in zip(raw.ch_names, probe)
                  if np.allclose(row, np.round(row), atol=1e-6)]

    known_codes = set(config.trigger_map_sart) | set(config.trigger_map_sleep)
    print(f'\n--- trigger candidates: channels holding whole numbers ---')
    if not candidates and len(raw.annotations):
        print('  none - so the annotations above are the triggers')
    elif not candidates:
        print('  none, and no annotations either. This file carries no '
              'triggers at all, ask the lab where they went')
    for ch in candidates:
        row = raw.get_data(picks=[ch])[0]   # this one over the whole recording
        values, counts = np.unique(np.round(row).astype(np.int64),
                                   return_counts=True)
        nonzero = sorted([(int(v), int(c)) for v, c in zip(values, counts) if v],
                         key=lambda vc: -vc[1])
        if not nonzero:
            print(f'  {ch:22} only zeros over the whole recording -> a flat/dead '
                  f'channel, not a trigger line')
            continue

        codes = {v for v, _ in nonzero}
        print(f'  {ch:22} {len(codes)} non-zero level(s), most common first '
              f'(value x samples):')
        print(f'      {nonzero[:12]}{" ..." if len(nonzero) > 12 else ""}')
        if len(codes) == 1:
            print(f'      -> one level only: a "single-value" lab. The pulses '
                  f'carry no code, it has to come from the log file')
        elif len(codes & known_codes) >= max(3, len(codes) // 2):
            print(f'      -> {len(codes & known_codes)} of {len(codes)} levels are '
                  f'codes of config.trigger_map_*: a "trigger-channel" lab')
        else:
            print(f'      -> several levels, but only {len(codes & known_codes)} '
                  f'of them are known trigger codes. Probably still '
                  f'"single-value", with the other levels as edge artefacts: '
                  f'C06 pulses at 3 and shows 1 and 2 as one-sample flanks. '
                  f'The most common level ({nonzero[0][0]}) is then the pulse - '
                  f'count those and compare with the log file')

    # --- something to paste and correct ------------------------------------
    guess = {}
    for ch in raw.ch_names:
        up = ch.upper()
        if 'EOG' in up:            typ = 'eog'
        elif 'EMG' in up or 'CHIN' in up or 'JAW' in up: typ = 'emg'
        elif 'ECG' in up or 'EKG' in up: typ = 'ecg'
        elif types[ch] == 'stim':  typ = 'stim'
        elif ch in montage:        typ = 'eeg'
        else:                      typ = 'misc'   # <- check every one of these
        guess.setdefault(typ, []).append(ch)
    import data_checks
    lab_id = data_checks.infer_lab_id(file)
    print(f'\n--- paste into load_raw and correct, especially the "misc" ---')
    print(f"    if lab_id=='{lab_id}':")
    print(f"        name = '?'")
    print(f"        eeg_reference = ['XXX']   # <- the mastoids of this lab")
    print(f'        channel_types = {{')
    for typ, chs in guess.items():
        print(f'            {typ!r}: {chs},')
    print(f'        }}')
    return raw


if __name__ == '__main__':
    # helper to add a new lab: open one of its files and print everything
    # needed to write its branch of load_raw above
    from meg_utils import misc

    file = misc.choose_file(exts=['vhdr', 'fif', 'edf', 'bdf'],
                            title='Choose a recording of the new lab')
    raw = describe_recording(file)
