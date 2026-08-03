#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 11:16:53 2026

file with helper functions for checking the data, especially log files

@author: simon.kern
"""
import os
import re
import logging
import hashlib
from fnmatch import fnmatch
import config
import difflib
from pathlib import Path
import mne
import meg_utils
from meg_utils import misc
import pandas as pd
import numpy as np
import warnings
from deepdiff import DeepDiff
import shutil
import telegram_utils
import data_loading

# levels accepted by RawRecording.log(), with 'warn' as alias for 'warning'
LEVELS = {'warn': logging.WARNING,
          'warning': logging.WARNING,
          'error': logging.ERROR}

logger = logging.getLogger(__name__)
if not logger.handlers:
    # own handlers + no propagation: messages always land in both console and
    # log file, no matter whether the importing script configured logging
    # itself (set logger.propagate=True to also get them in automatization.log)
    logger.setLevel(logging.WARNING)
    logger.propagate = False

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
    logger.addHandler(console)

    logfile = logging.FileHandler(config.nextcloud_dir / 'warnings.log')
    logfile.setFormatter(logging.Formatter('%(asctime)s\t%(levelname)s\t%(message)s',
                                           datefmt='%Y-%m-%d %H:%M:%S'))
    logger.addHandler(logfile)


def load_export_csv(lab_id):
    """load the export csv for a given lab

    the export csv contains all participants and their status"""
    csv_file = config.nextcloud_dir / lab_id / f'{lab_id}_export.csv'
    df = pd.read_csv(csv_file)
    df = df.set_index('participant_id')
    return df

def infer_participant_id(file):
    """for a given file, try to infer the participant id"""
    file = Path(file)
    # for now, this is just a very stupid heuristic that might be wrong
    subj_id = file.stem.split('_')[1]
    assert len(subj_id)==6, f'{subj_id=} is not 6 chars long'  # sanity check
    assert all([x.isupper() or x.isnumeric() for x in subj_id])  # sanity check
    return subj_id


def infer_lab_id(path):
    """Extract a unique lab ID of the form CXX from a path or string.

    Parameters
    ----------
    path : str or Path
        The file or directory path to search.

    Returns
    -------
    str
        The extracted lab ID.

    Raises
    ------
    ValueError
        If no lab IDs or multiple conflicting lab IDs are found.
    """
    path_str = str(path)
    pattern = r"\bC\d+(?=[^a-zA-Z0-9]|$)"

    matches = re.findall(pattern, path_str)

    if not matches:
        raise ValueError(f"No labid found in path={path}")

    unique_ids = list(set(matches))

    if len(unique_ids) > 1:
        raise ValueError(f"Several labids ({unique_ids}) found in path={path}")
    return unique_ids[0]

def infer_condition(file):
    """for a given file, try to infer if it's SART or SLEEP

    follow some heuristics, if they are unanimously agree, report that condit.
    """
    file = Path(file)
    lab_id = infer_lab_id(file)

    inferred = set()

    # if it's in the file, it's clear!
    if "SART" in str(file): inferred.add("SART")
    if "STIM" in str(file): inferred.add("SLEEP")
    if "SLEEP" in str(file): inferred.add("SLEEP")

    # if there's a matfile that has a similar name, that should be a SART
    mat_files = misc.list_files(file.parent, patterns=f'{file.stem}*.mat')
    inferred.add("SART" if mat_files else "SLEEP")

    # also check the export CSV, if any of the participant ids occur
    # in the file name, that is the participant id, definitively
    df = load_export_csv(lab_id)
    for participant_id in df.index:
        if participant_id in str(file):
            condition = df.loc[participant_id].exp_condition
            if condition=='wake':
                inferred.add("SART")
            elif condition=='sleep':
                inferred.add("SLEEP")
            else:
                warnings.warn(f'unknown {condition=} for {lab_id}/{participant_id} in csv')

    # we hope this never happens, but maybe sometimes people accidentially
    # supply the .mat files for SLEEP, who knows
    if len(inferred)>1:
        raise ValueError(f"Several possible conditions inferred for {file}")
    return list(inferred)[0]


def infer_log_files(file, lab_id=None, participant_id=None, condition=None):
    """for a specific recording file (VHDR/EDF/etc.), infer the log file"""
    file = Path(file)
    condition = infer_condition(file)

    log_files = misc.list_files(file.parent, patterns=f'{file.stem}*.log')

    if condition=='SLEEP':
        # "there should be one log file"
        assert len(log_files)==1

    elif condition=='SART':
        # "four files should be present here"
        assert len(log_files)==2

    if lab_id is None:
        lab_id = infer_lab_id(file)
    if participant_id is None:
        participant_id = infer_participant_id(file)
    if condition is None:
        condition = infer_condition(file)
    for log_file in log_files:
        sanity_check_is_correct_log_file(log_file, lab_id, participant_id, condition)
    return log_files

def infer_trigger_setup(raw, lab_id):
    """labs can save triggers as annotations or inside a trigger channel.
    in the latter case, there can be single-value labs or regular
    trigger channel labs

    Returns
    -------
    str
        'annotations'     : the triggers are already in raw.annotations
        'trigger-channel' : a stim channel that carries the trigger values
        'single-value'    : a stim channel that only pulses, always the same
                            value, so the values must come from the log file
    """
    if lab_id == 'C03':
        return 'annotations'
    elif lab_id == 'C06':
        return 'single-value'
    elif lab_id == 'XXX':
        return 'trigger-channel'

    # I don't have the full list available right now, so here's some logic to
    # infer the trigger setup from the raw file itself.

    annotations = filter_annotations(raw.annotations)

    if len(annotations)>0:
        return 'annotations'

    # 'stim' must be in raw.get_channel_types(), else give a warning. that
    # must then be added to load_raw routine for that lab. we also expect
    # that only one stim channel is there
    stim_channels = [ch for ch, ch_type in zip(raw.ch_names,
                                               raw.get_channel_types())
                     if ch_type=='stim']
    if len(stim_channels)==0:
        raise NotImplementedError(f'no annotations and no stim channel for '
                                  f'{lab_id=}, please add the channel types '
                                  f'for this lab to data_loading.load_raw')
    if len(stim_channels)>1:
        warnings.warn(f'several stim channels for {lab_id=}: {stim_channels}, '
                      f'using {stim_channels[0]}. Please set the channel types '
                      f'for this lab in data_loading.load_raw')

    # if the channel only ever sends one and the same value, the value cannot
    # tell the events apart and must come from the log file
    trigger_data = raw.get_data(stim_channels[0])
    values = set(np.unique(trigger_data)) - {0}
    return 'single-value' if len(values)<2 else 'trigger-channel'

def sanity_check_is_correct_log_file(log_file, lab_id, participant_id, condition):
    assert isinstance(log_file, (str, os.PathLike))
    with open(log_file, 'r') as f:
        log = f.read().strip()
    # sanity checks
    assert log.count("MBEDS_sleepstimGUI") < 2
    assert log.count("MBEDS_SART") < 2
    assert log.count("MBEDS_sleepstimGUI") != log.count("MBEDS_SART")
    if condition=='SLEEP':
        assert log.count("MBEDS_sleepstimGUI")
    if condition=='SART':
        assert log.count("MBEDS_SART")

    assert participant_id in log
    assert lab_id in log


def check_log_is_as_expected(log_files, lab_id, subj_id, condition):
    """checks that the log files contain what we expect they should contain

    1. loads the anticlust csv file and checks if the log files match the values
    2. checks that 75 control sounds are played in SART and each other thrice"""
    if not isinstance(log_files, list):
        log_files = [log_files]
    csv_file = config.nextcloud_dir / f'{lab_id}/stimulation_files/{lab_id}_{subj_id}_anticlust.csv'
    assert csv_file.exists(), f'Fatal: Anticlust file not found! {csv_file=}'
    df = pd.read_csv(csv_file)

    extrac_num = lambda x: int(''.join([s for s in x if s.isdigit()]))
    cues = df[df.stim_type=='cue'].filename.map(extrac_num).values

    for file in log_files:
        if condition=='SART':
            df_trig = log_to_triggers(file, condition)
            mask = df_trig.name.map(lambda x: x.startswith('sound') and not 'control' in x)
            df_trig_filt = df_trig[mask]

            # check all values of log file are in the anticlust file
            for code in df_trig_filt.code.values:
                assert code-128 in cues, f'code in log that is not in anticlust! {code=}, {cues=}'

            # check all values of anticlust file are in the log file
            for cue in cues:
                assert cue+128 in df_trig_filt.code.values, f'anticlust cue that is not in log! {code=}, {cues=}'

            assert (num_ctrl:=sum(df_trig.code==227))==75, \
                f'fewer control sounds than expected! {num_ctrl=}'

            u, c = np.unique(df_trig_filt.code, return_counts=True)
            mapping = dict(zip(u, c))
            assert set(mapping.values())==set([3]), 'number of triggers not as expected! {mapping=}'

        elif condition=='SLEEP':
            df_trig = log_to_triggers(file, condition)
            mask = df_trig.name.map(lambda x: x.startswith('sound') and not 'control' in x)
            df_trig_filt = df_trig[mask]

            # check all values of log file are in the anticlust file
            for code in df_trig_filt.code.values:
                assert code-128 in cues, f'code in log that is not in anticlust! {code=}, {cues=}'
            # there's no other check possible, as there's no upper or lower
            # limit of how many times the triggers were sent.

def check_annotations_to_logfiles(annotations, log_files, condition, raise_err=False):
    """given the annotations of a recording, check them against the log files

    annotations can come from raw.annotations, or straight from
    annotations_from_triggers() / annotations_from_single_value_triggers()
    before they are applied to a raw."""
    # only extract trigger-relevant annotations
    annotations = filter_annotations(annotations)
    if not isinstance(log_files, list):
        log_files = [log_files]
    msg = ["Annotations <-> log files check"]

    if condition=='SLEEP':
        df = log_to_triggers(log_files[0], condition)
    if condition=='SART':
        df = pd.concat([log_to_triggers(f, condition) for f in log_files])

    # check same number of annotations
    msg += ["Same number of triggers?"]
    if len(annotations)==len(df):
        msg += ["    -> SAME!"]
    else:
        msg += [f"    -> ERROR: {len(annotations)=} and log {len(df)=}"]
        if raise_err:
         raise ValueError(f'different number of triggers {len(annotations)=} and log {len(df)=}')

    # check same number for each trigger value

    annotation_codes = [_annotation2code(annot) for annot in annotations]
    counts_log = dict(zip(*np.unique(df.code.values, return_counts=True)))
    counts_raw = dict(zip(*np.unique(annotation_codes, return_counts=True)))

    diff = DeepDiff(counts_log, counts_raw)
    msg += ["Individual trigger counts per trigger value?"]
    if diff=={}:
        msg += ["    -> SAME!"]
    else:
        msg += [f"    -> ERROR: {diff=}"]

    # check same order. only possible if there's the same number of both,
    # else numpy refuses to compare the two arrays
    msg += ["Same trigger order?"]
    if len(annotation_codes)!=len(df):
        msg += [f"    -> ERROR: cannot compare, {len(annotation_codes)} annotations vs {len(df)} triggers in log"]
    elif np.all(df.code.values==annotation_codes):
        msg += ["    -> SAME!"]
    else:
        msg += [f"    -> ERROR: order of log files and annotations is different!"]
    return '\n'.join(msg)

def log_to_triggers(log_file, condition):
    """given a log file, extract the expected triggers"""
    assert isinstance(log_file, (str, os.PathLike))
    with open(log_file, 'r') as f:
        log = f.read().strip()
        lines = log.splitlines()

    if "TRIGGER" in log:
        df = _extract_triggers_TRIGGER(lines, condition)
        if condition=="SLEEP":
            df2 = _extract_triggers_sleep_legacy(lines, ignore_TRIGGER=True)
        elif condition=="SART":
            df2 = _extract_triggers_sart_legacy(lines, ignore_TRIGGER=True)

        # RESUME was not in log file!! need to ignore for this sanity check
        diff = DeepDiff(df[df.code!=7].code.values, df2.code.values)
        assert diff=={}, f'sanity check failed for comparing legacy vs new log file coding schema! {diff=}'
    else:
        if condition=="SLEEP":
            df =_extract_triggers_sleep_legacy(lines)
        elif condition=="SART":
            df = _extract_triggers_sart_legacy(lines)
    return df

def _extract_triggers_TRIGGER(lines, condition):
    """newer log files write actual 'TRIGGER' to the file, easier to extract"""
    triggers = []
    for line in lines:

        if not line.startswith("["):
            # ignore non timestamped lines
            continue

        if not "TRIGGER" in line:
            # ignore non timestamped lines
            continue

        time, name = line[1:].strip().split('] ', 1)
        # print(name)
        triggers += [(float(time), int(name.replace('TRIGGER ', "")))]
    df = pd.DataFrame(triggers, columns=['time', 'code'])
    trigger_map = config.trigger_map_sleep if condition=='SLEEP' else config.trigger_map_sart
    df['name'] = df.code.apply(lambda x: trigger_map[x])
    return df

def _extract_triggers_sleep_legacy(lines, ignore_TRIGGER=False):
    """older log files write don't tell us which trigger they sent.
        in this case, we need to infer it from the log somehow"""
    triggers = []
    for line in lines:
        if not line.startswith("["):
            # ignore non timestamped lines
            continue
        time, name = line[1:].strip().split('] ', 1)
        no_trigger = ["START ", "BGVOL", "STIMVOL", "SLEEPDURATION"]
        if any([name.startswith(x) for x in no_trigger]):
            continue

        # for comparison reasons, we can also parse these, but ignore TRIGGER
        if ignore_TRIGGER and "TRIGGER" in line:
            continue

        mapping = {"BACKGROUNDTESTON": 8,
                   "LIGHTSOFF": 254,
                   "STARTSTIM": 7,
                   "STOPSTIM": 6}

        if name.startswith("STIM "):
            _, code, name =  name.split(" ", 2)
            code = int(code) + 128
        elif name.startswith("END "):
            code = 255
        elif name in mapping:
            code = mapping[name]
        else:
            assert False, name
        # print(name)
        triggers += [(float(time), code, name)]
    df = pd.DataFrame(triggers, columns=['time', 'code', 'description'])
    df['name'] = df.code.apply(lambda x: config.trigger_map_sleep[x])
    return df

def _extract_triggers_sart_legacy(lines, ignore_TRIGGER=True):
    """older log files write don't tell us which trigger they sent.
        in this case, we need to infer it from the log somehow"""
    triggers = []
    for line in lines:
        if not line.startswith("["):
            # ignore non timestamped lines
            continue
        time, name = line[1:].strip().split('] ', 1)
        no_trigger = ["Trial ", "MASK ", "MISSED ",
                      "CORRECT ", "INCORRECT ", "NO STIM "]
        if any([name.startswith(x) for x in no_trigger]):
            continue

        # for comparison reasons, we can also parse these, but ignore TRIGGER
        if ignore_TRIGGER and "TRIGGER" in line:
            continue

        if name.startswith("NON-TARGET DIGIT "):
            code = 32
        elif name.startswith("START "):
            code = 254
        elif name.startswith("TARGET DIGIT "):
            code= 33
        elif name.startswith("KEYPRESS "):
            code= 64
        elif name.startswith("END "):
            code = 255
        elif name.startswith("PROBE "):
            code = 16
        elif name.startswith("PROBE_RESPONSE "):
            _, _, res =  name.split(" ", 2)
            code = 16 + int(res[1:-1])
        elif name.startswith("STIM "):
            _, code, name = name.split(" ", 2)
            code = int(code) + 128
        elif name.startswith("BREAK "):
            code = 6
        else:
            assert False, name
        # print(name)
        triggers += [(float(time), code, name)]
    df = pd.DataFrame(triggers, columns=['time', 'code', 'description'])
    df['name'] = df.code.apply(lambda x: config.trigger_map_sart[x])
    return df

def _annotation2code(annotation):
    """for a raw.annotation[0], return the trigger code
    this function might need adaptation for all the different systems.
    Most brainvision systems have a 'Stimulus/SXXX' standard, but other
    systems might do it differently, that needs to be implemented here then.
    """
    desc = annotation['description']
    numbers = re.findall(r'\d+', desc)
    assert desc.startswith('Stimulus/S'), f'{desc=}'  # probably only valid for BrainVision
    assert len(numbers)==1
    return int(numbers[0])

def filter_annotations(annotations, ignore=["Comment/*"]):
    """filter annotations such that comments are removed

    Takes and returns an mne.Annotations (a list of annotations works as
    input, too), so the result can go straight into raw.set_annotations()
    or into check_annotations_to_logfiles().
    """
    kept = [annot for annot in annotations
            if not any([fnmatch(annot['description'], p) for p in ignore])]

    # keep the time reference, else the onsets would change their meaning
    orig_time = getattr(annotations, 'orig_time', None)
    return mne.Annotations(onset=[annot['onset'] for annot in kept],
                           duration=[annot['duration'] for annot in kept],
                           description=[annot['description'] for annot in kept],
                           orig_time=orig_time)



def annotations_from_triggers(raw, log_files, condition, stim_channel=None,
                              min_samples=3):
    """create annotations for recordings that send the actual trigger values.

    The normal case: the trigger channel carries the trigger code itself, so
    each pulse already says which event it is and no pairing with the log file
    is necessary (unlike annotations_from_single_value_triggers). The log
    file(s) are only used to verify the result, as a safeguard against pulses
    that were lost or written with the wrong value.

    Parameters
    ----------
    raw : mne.io.Raw
        The recording, must contain the trigger channel.
    log_files : str | Path | list
        Log file(s) belonging to this recording, used for verification only.
        SART has two, which are compared in sorted order (their name carries
        the timestamp, so sorting puts the runs in the order they happened).
    condition : str
        Either 'SART' or 'SLEEP', selects the trigger map to translate with.
    stim_channel : str, optional
        Channel to read the triggers from. If None, mne picks it itself.
    min_samples : int
        Minimum length of a pulse in samples for it to count as a trigger.

    Returns
    -------
    mne.Annotations
        Annotations with description 'Stimulus/S{code}' - the same format that
        _annotation2code() and check_annotations_to_logfiles() expect, and the
        same format that annotations_from_single_value_triggers() produces, so
        both kinds of recording look identical downstream. Apply them via
        raw.set_annotations(annots).

    Raises
    ------
    ValueError
        If a trigger value is not in the trigger map of this condition, or if
        the triggers do not match the log file(s) in number or in order.
    """
    assert condition in ('SART', 'SLEEP'), f'unknown {condition=}'
    if not isinstance(log_files, list):
        log_files = [log_files]
    log_files = sorted(log_files, key=lambda f: Path(f).name)

    trigger_map = (config.trigger_map_sart if condition == 'SART' else
                   config.trigger_map_sleep)

    events = mne.find_events(raw, stim_channel=stim_channel,
                             min_duration=min_samples / raw.info['sfreq'],
                             verbose='error')

    # a value we cannot translate means we are misreading the channel
    unknown = set(events[:, 2]) - set(trigger_map)
    if unknown:
        raise ValueError(f'trigger value(s) {sorted(map(int, unknown))} are not in the '
                         f'{condition} trigger map - is this the right '
                         f'condition/channel?')

    # the values are trustworthy here, the log file only confirms them
    expected = pd.concat([log_to_triggers(f, condition) for f in log_files])
    if len(events) != len(expected):
        raise ValueError(f'found {len(events)} triggers in the recording, but '
                         f'the log file(s) contain {len(expected)}')

    mismatch = np.flatnonzero(events[:, 2] != expected.code.values)
    if len(mismatch):
        i = mismatch[0]
        raise ValueError(f'trigger {i} is {events[i, 2]} in the recording but '
                         f'{expected.code.values[i]} ({expected.name.values[i]}) '
                         f'in the log file - {len(mismatch)} mismatch(es) total')

    # description in BrainVision style, so _annotation2code() can read it back
    event_desc = {code: f'Stimulus/S{code}' for code in trigger_map}
    return mne.annotations_from_events(events, sfreq=raw.info['sfreq'],
                                       event_desc=event_desc,
                                       first_samp=raw.first_samp,
                                       verbose='error')


def annotations_from_single_value_triggers(raw, log_files, condition,
                                           stim_channel=None, min_samples=3,
                                           max_drift=0.25):
    """create annotations for recordings with a single-value trigger channel.

    Some systems (e.g. the Nihon Kohden setups) do not send the actual trigger
    value, but only a pulse of always the same height on a trigger/DC channel.
    The pulse itself therefore carries no information about *which* event it
    marks - that only exists in the log file. So the n-th pulse is paired with
    the n-th trigger of the log file and gets the log file's trigger code.

    Since the matching is purely positional, it is only valid if not a single
    pulse was lost or added. Two safeguards: the number of pulses must equal
    the number of triggers in the log file(s), and the relative timing of
    every pair must agree within max_drift seconds. Timing is relative because
    log timestamps and recording samples have unrelated zero points - each log
    file is aligned on its own first trigger.

    Parameters
    ----------
    raw : mne.io.Raw
        The recording, must contain the trigger channel.
    log_files : str | Path | list
        Log file(s) belonging to this recording. SART has two, which are
        processed in sorted order, each aligned to its own segment of pulses
        (their timestamps both start near zero, so they cannot be pooled).
    condition : str
        Either 'SART' or 'SLEEP'.
    stim_channel : str, optional
        Channel to look for pulses on, e.g. 'DC04' or 'trigger'. If None, mne
        picks the stim channel itself.
    min_samples : int
        Minimum length of a pulse in samples for it to count as a trigger.
    max_drift : float
        Maximum tolerated timing difference in seconds between a log trigger
        and its pulse, relative to the first trigger of the same log file.

    Returns
    -------
    mne.Annotations
        Annotations with description 'Stimulus/S{code}' - the same format that
        _annotation2code() and check_annotations_to_logfiles() expect, so the
        result can be cross-checked with the very same functions used for
        systems that write their trigger values themselves. Apply them via
        raw.set_annotations(annots).

    Raises
    ------
    ValueError
        If the pulses cannot be matched to the log file(s), either by count or
        because the drift of a pair exceeds max_drift. Raised (not logged) so
        that no half-matched annotations are ever returned.
    """
    if not isinstance(log_files, list):
        log_files = [log_files]
    # both log files of a SART start near zero, so their order defines which
    # segment of pulses they belong to. The timestamp in the name gives it.
    log_files = sorted(log_files, key=lambda f: Path(f).name)

    sfreq = raw.info['sfreq']
    events = mne.find_events(raw, stim_channel=stim_channel,
                             min_duration=min_samples / sfreq, verbose='error')

    dfs = [log_to_triggers(log_file, condition) for log_file in log_files]
    n_expected = sum([len(df) for df in dfs])
    if len(events) != n_expected:
        raise ValueError(f'found {len(events)} pulses in the recording, but '
                         f'the log file(s) contain {n_expected} triggers - '
                         f'cannot match them positionally')

    onsets, descriptions = [], []
    pos = 0
    for log_file, df in zip(log_files, dfs):
        if len(df) == 0:
            continue
        segment = events[pos:pos + len(df)]
        pos += len(df)

        # zero points of log file and recording are unrelated, so compare
        # everything relative to the first trigger of this log file
        offset_raw = segment[0, 0] / sfreq
        offset_log = df.time.values[0]

        for (_, trigger), event in zip(df.iterrows(), segment):
            drift = abs((event[0] / sfreq - offset_raw)
                        - (trigger.time - offset_log))
            if drift > max_drift:
                raise ValueError(
                    f'trigger {trigger["name"]} of {Path(log_file).name} is '
                    f'{drift:.3f}s off its pulse (max_drift={max_drift}s) - '
                    f'pulses and log file are probably not the same events')
            # first_samp: annotation onsets are relative to the data start
            onsets += [(event[0] - raw.first_samp) / sfreq]
            descriptions += [f'Stimulus/S{trigger.code}']

    return mne.Annotations(onset=onsets, duration=0, description=descriptions)

class RawRecording(object):
    def __init__(self, eeg_file, run_checks=True):
        assert isinstance(eeg_file, (str, os.PathLike)), 'must supply a Path or str'
        # this is the recording filename, full path, e.g. "xx/xx/recording.edf"
        self.eeg_file = Path(eeg_file)  # e.g .vhdr/edf/fif file
        self.log_files = []   # place found log_file(s) into this
        self.mat_files = []   # this contains the .mat output file(s)
        self.extra_files = []  # any extra files that we DO want copied
        self.other_files = [] # any file that is not log/mat. should be empty
        self.vhdr_data = None   # only used for Brainvision format
        self.vhdr_marker = None # only used for Brainvision format
        self._lab_id = None     # e.g. C05
        self._subj_id = None    # e.g. A2G15X
        self._condition = None  # either "SART" or "SLEEP"
        self.annotations = None  # filled by run_checks()
        # here we collect all messages emitted via self.log()
        self.logs = {'warning': [], 'error': []}
        self.verified = False

        # collect all auxiliary files
        self.list_sidecars()

        if self.eeg_file.suffix.lower() == '.vhdr':
            assert self.vhdr_data is not None, self.log('error', f'No EEG/DAT file for VHDR file: {self.eeg_file=}, needs to be uploaded!')
            assert self.vhdr_marker is not None, self.log('error', f'No VMRK file for VHDR file: {self.eeg_file=}, needs to be uploaded!')

        # step 3:
        if run_checks:
            self.run_checks()

    def run_checks(self):
        """run checks on the EEG files

        1. verify mne can load the file at all
        2. check if the right number of sidecar files (log/mat) are present
        3. check that the log files match the anticlust file of this subject
        4. get the annotations: either they are already in the recording, or
           they are built from the trigger channel + the log files
        5. verify those annotations against the log files, and save them
           next to the recording so they are copied along with it
        """

        # step 1: verify mne can actually load this file. without it, none of
        # the trigger checks below can run, so give up right away
        try:
            raw = data_loading.load_raw(self.eeg_file, lab_id=self.lab_id)
        except Exception as e:
            self.log('error', f'mne could not load this file: {e}')
            return

        # step 2: verify the side-cars are all present and are what we expect
        self.verify_sidecars()

        # step 3: check log-files match anticlust and triggers are as expected
        check_log_is_as_expected(self.log_files, self.lab_id, self.subj_id, self.condition)

        # step 4: check that we have annotations and if not, create them
        trigger_setup = infer_trigger_setup(raw, self.lab_id)
        if trigger_setup=='single-value':
            annotations = annotations_from_single_value_triggers(raw, self.log_files, self.condition)
        elif trigger_setup=='trigger-channel':
            annotations = annotations_from_triggers(raw, self.log_files, self.condition)
        elif trigger_setup=='annotations':
            # the recording already carries them, only the comments must go
            annotations = filter_annotations(raw.annotations)
        else:
            raise ValueError(f'unexpected {trigger_setup=}')

        # step 5: verify the annotations against the log file(s)
        report = check_annotations_to_logfiles(annotations, self.log_files,
                                               self.condition)
        if 'ERROR' in report:
            self.log('error', f'annotations do not match the log files:\n{report}')

        # save them next to the recording, and mark them for copying, so that
        # the triggers survive independently of the recording's own format.
        # fif is the only one of the three formats that reads back unchanged:
        # csv stores absolute timestamps and moves orig_time to the first
        # annotation, and txt is comma separated without quoting, so a
        # description that contains a comma makes the reader fail. The name
        # must end in _annot.fif, else mne warns about the file name.
        self.annotations = annotations
        annot_file = self.eeg_file.with_name(f'{self.eeg_file.stem}_annot.fif')
        annotations.save(annot_file, overwrite=True)
        if annot_file not in self.extra_files:
            self.extra_files += [annot_file]

        self.verified = not self.logs['error']
        return annotations

    @property
    def lab_id(self):
        """e.g. C05, inferred from the recording file name"""
        if self._lab_id is None:
            self._lab_id = infer_lab_id(self.eeg_file)
        return self._lab_id

    @property
    def subj_id(self):
        """e.g. A2G15X, inferred from the recording file name"""
        if self._subj_id is None:
            self._subj_id = infer_participant_id(self.eeg_file)
        return self._subj_id

    @property
    def condition(self):
        """either "SART" or "SLEEP", inferred from the recording file name"""
        if self._condition is None:
            self._condition = infer_condition(self.eeg_file)
        return self._condition

    @property
    def file_id(self):
        """e.g. C05/A2G15X"""
        return f'{self.lab_id}/{self.subj_id}'

    @property
    def location(self):
        """where the data currently lives: 'flstorage' or 'nextcloud'"""
        eeg_file = Path(self.eeg_file)
        # data_dir is None on machines without flstorage access
        if config.data_dir is not None and eeg_file.is_relative_to(config.data_dir):
            return 'flstorage'
        if eeg_file.is_relative_to(config.nextcloud_dir):
            return 'nextcloud'
        return None

    def __repr__(self):
        return f'RawRecording({self.file_id} - {self.condition})'

    def log(self, level, msg):
        """collect a warning/error, and write it to console and log file

        The message is stored in self.logs[level] and written out immediately,
        but *not* sent to telegram - call send_logs() for that.

        Returns the (prefixed) message so it can double as an assertion
        message, e.g. `assert cond, self.log('error', '...')`: since Python
        only evaluates the assert message on failure, log runs exactly when
        the assertion trips, recording it before the AssertionError is raised.

        Parameters
        ----------
        level : str
            'warn'/'warning' or 'error'.
        msg : str
            The message, gets prefixed with the file_id.
        """
        assert level.lower() in LEVELS, f'{level=} must be one of {list(LEVELS)}'
        levelno = LEVELS[level.lower()]
        level = logging.getLevelName(levelno).lower()  # 'warning' or 'error'

        msg = f'[{self.file_id}] {msg}'
        self.logs[level] += [msg]

        # the logger's handlers write to console and log file immediately
        logger.log(levelno, msg)

        return msg

    def send_logs(self, force=False):
        """send all collected warnings and errors to telegram, errors first

        Each message should only be sent once: the message (sans timestamp) is
        hashed and only sent if the hash isn't already in
        config.nextcloud_dir/telegram-warnings.txt

        Parameters
        ----------
        force : bool
            If True, send everything again, even if it was sent before.

        Returns
        -------
        list
            The messages that were actually sent.
        """
        messages = [(level, msg) for level in ('error', 'warning')
                    for msg in self.logs[level]]
        if not messages:
            return []

        telegram_warnings_file = config.nextcloud_dir / 'telegram-warnings.txt'
        sent_hashes = set()
        if telegram_warnings_file.exists():
            with open(telegram_warnings_file, 'r') as f:
                sent_hashes = {line.split(':', 1)[0] for line in f.read().splitlines()}

        to_send = []
        for level, msg in messages:
            msg_hash = hashlib.md5(msg.encode()).hexdigest()
            if msg_hash in sent_hashes and not force:
                continue
            sent_hashes.add(msg_hash)  # don't send duplicates twice in one go
            to_send += [(msg_hash, f'{level.upper()}: {msg}')]

        if not to_send:
            return []

        telegram_utils.send_message('\n'.join(msg for _, msg in to_send))
        with open(telegram_warnings_file, 'a') as f:
            for msg_hash, msg in to_send:
                f.write(f'{msg_hash}:{msg}\n')
        return [msg for _, msg in to_send]

    def list_sidecars(self):
        """match all files in the recording's folder that share the same
        lab id and subj id, and classify them into log files / mat files.

        leftover files that are neither .log nor .mat are put into
        other_files and trigger a warning"""
        folder = Path(self.eeg_file).parent
        sidecars = misc.list_files(folder, patterns=f'*{self.subj_id}*', as_path=True)

        log_files, mat_files, other_files = [], [], []
        for file in sidecars:
            suffix = file.suffix.lower()
            if str(file) == str(self.eeg_file):
                continue
            elif suffix == '.log':
                log_files += [file]
            elif suffix == '.mat':
                mat_files += [file]
            elif suffix in ('.eeg', '.dat'):  # Brainvision data companion
                self.vhdr_data = file
            elif suffix == '.vmrk':            # Brainvision marker companion
                self.vhdr_marker = file
            elif suffix == self.eeg_file.suffix.lower():
                self.log('error', f'Multipart file detected? {file=} please manually merge and scan again')
            else:
                other_files += [file]

        self.log_files = log_files
        self.mat_files = mat_files
        self.other_files = other_files

        if other_files:
            self.log('warning', f'unexpected sidecar files found: {other_files}, please look manually')
        return sidecars


    def verify_sidecars(self):
        """Check if we have the log files we need
        ERROR if log files are missing
        WARNING if there are some files that are superfluous"""
        if self.condition == 'SART':
            assert len(self.log_files) == 2, \
                self.log('error', f'expected 2 .log files for SART, got {len(self.log_files)}: {[f.name for f in self.log_files]}. Please remove manually!')
            assert len(self.mat_files) == 2, \
                self.log('error', f'expected 2 .mat files for SART, got {len(self.mat_files)}: {[f.name for f in self.mat_files]}. Please remove manually!')

        if self.condition == 'SLEEP':
            assert len(self.log_files) == 1, \
                self.log('error', f'expected 1 .log file for SLEEP, got {len(self.log_files)}: {[f.name for f in self.log_files]}. Please remove manually!')
            assert len(self.mat_files) == 0, \
                self.log('warning', f'expected 0 .mat files for SLEEP, got {len(self.mat_files)}: {[f.name for f in self.mat_files]}. Please remove manually!')

        for log_file in self.log_files:
            sanity_check_is_correct_log_file(log_file, self.lab_id, self.subj_id, self.condition)


    def create_report(self, open_browser=False):
        """build the HTML data report for this recording"""
        import create_report  # local import to avoid circular import
        return create_report.create_report(self.eeg_file, result=self,
                                            open_browser=open_browser)


    def copy_to_flstorage(self, remove=False):
        """copy all files to the permanent FLSTORAGE, verifying each with MD5.

        Source files are only deleted once every copy has succeeded and been
        hash-verified, so a partial failure never leaves data deleted. On
        success the path attributes (eeg_file, log_files, mat_files,
        vhdr_data, vhdr_marker) are updated to point at the new location.

        Parameters
        ----------
        remove : bool
            If True, delete the source files after all copies succeeded.
        """
        to_copy = [self.eeg_file] + self.log_files + self.mat_files + self.extra_files

        if self.eeg_file.suffix.lower() == '.vhdr':
            # here we need to actually copy two more files
            to_copy += [f for f in (self.vhdr_data, self.vhdr_marker) if f is not None]

        subj_dir = config.data_dir / self.lab_id / self.subj_id
        subj_dir.mkdir(parents=True, exist_ok=True)

        # phase 1: copy and verify everything before touching any source file
        mapping = {}
        for file in to_copy:
            new_file = subj_dir / file.name
            shutil.copy2(file, new_file)
            assert misc.hash_file(file) == misc.hash_file(new_file), \
                f'hash mismatch! copy failed for {file}'
            mapping[file] = new_file

        # phase 2: all copies verified -> now it is safe to delete sources
        if remove:
            for file in to_copy:
                file.unlink()

        # phase 3: update path attributes to the new location
        self.eeg_file = mapping[self.eeg_file]
        self.log_files = [mapping[f] for f in self.log_files]
        self.mat_files = [mapping[f] for f in self.mat_files]
        self.extra_files = [mapping[f] for f in self.extra_files]
        if self.vhdr_data is not None:
            self.vhdr_data = mapping[self.vhdr_data]
        if self.vhdr_marker is not None:
            self.vhdr_marker = mapping[self.vhdr_marker]
