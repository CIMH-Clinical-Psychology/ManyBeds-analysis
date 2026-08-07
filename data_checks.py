#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 11:16:53 2026

file with helper functions for checking the data, especially log files

@author: simon.kern
"""
import os
import re
import time
import json
import html
import logging
import logging.handlers
from functools import cached_property
from fnmatch import fnmatch
import config
from pathlib import Path
import mne
from meg_utils import misc
import pandas as pd
import numpy as np
import warnings
from deepdiff import DeepDiff
import shutil
import telegram_utils
import data_loading
import utils

# levels accepted by RawRecording.log(), with 'warn' as alias for 'warning'
LEVELS = {'info': logging.INFO,
          'warn': logging.WARNING,
          'warning': logging.WARNING,
          'error': logging.ERROR}

class TruncatingFileHandler(logging.handlers.RotatingFileHandler):
    """a RotatingFileHandler that starts over instead of keeping backups

    With backupCount=0 the handler of the stdlib rolls over but then keeps
    appending to the same file, so maxBytes does nothing at all. This one
    empties the file, which is what "no backups" should mean.
    """
    def doRollover(self):
        if self.stream:
            self.stream.close()
            self.stream = None
        self.mode = 'w'  # start the file over
        self.stream = self._open()
        self.mode = 'a'


logger = logging.getLogger(__name__)
if not logger.handlers:
    # own handlers + no propagation: messages always land in both console and
    # log file, no matter whether the importing script configured logging
    # itself (set logger.propagate=True to also get them in automatization.log)
    # INFO, so that the log says which checks ran, not only what went wrong
    logger.setLevel(logging.INFO)
    logger.propagate = False

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter('%(levelname)s: %(message)s'))
    logger.addHandler(console)

    logfile = TruncatingFileHandler(config.nextcloud_dir / 'automatization.log',
                                    maxBytes=5*1024*1024, backupCount=0)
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

def infer_condition(file, sidecars=[]):
    """for a given file, try to infer if it's SART or SLEEP

    follow some heuristics, if they are unanimously agree, report that condit.

    Each heuristic keeps the reason for its answer. If they do not agree, the
    error names every heuristic and what it concluded, because the fix is a
    different one for each: a wrong file name, a .mat file next to a SLEEP
    recording, or a wrong exp_condition in the export csv.

    Raises
    ------
    ValueError
        If the heuristics do not agree, or if none of them has an opinion.
    """
    assert isinstance(sidecars, list)
    file = Path(file)
    lab_id = infer_lab_id(file)

    # (condition, reason) of every heuristic that has an opinion
    evidence = []

    for side in [file] + sidecars:
        # if it's in the file, it's clear!
        if "SART" in str(side).upper():
            evidence += [("SART", f"'SART' is in the file name of {side}")]
        if "STIM" in str(side).upper():
            evidence += [("SLEEP", f"'STIM' is in the file name of {side}")]
        if "SLEEP" in str(side).upper():
            evidence += [("SLEEP", f"'SLEEP' is in the file name of {side}")]

    # also check the export CSV, if any of the participant ids occur
    # in the file name, that is the participant id, definitively
    df = load_export_csv(lab_id)
    for participant_id in df.index:
        if participant_id in str(file):
            condition = df.loc[participant_id].exp_condition
            csv_name = f'{lab_id}_export.csv'
            if condition=='wake':
                evidence += [("SART", f"{participant_id} is 'wake' in {csv_name}")]
            elif condition=='sleep':
                evidence += [("SLEEP", f"{participant_id} is 'sleep' in {csv_name}")]
            else:
                warnings.warn(f'unknown {condition=} for {lab_id}/{participant_id} in csv')

    inferred = set([condition for condition, _ in evidence])

    # we hope this never happens, but maybe sometimes people accidentially
    # supply the .mat files for SLEEP, who knows
    if len(inferred)!=1:
        reasons = '\n'.join([f'\t{condition}\t<- {why}' for condition, why in evidence])
        problem = ('Several possible conditions' if inferred else
                   'No condition could be')
        raise ValueError(f'{problem} inferred for {file.name}:\n{reasons}')
    return inferred.pop()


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

def infer_SART_log(log_file):
    """training or experiment?"""
    assert isinstance(log_file, (str, os.PathLike)), f'must be file path, but is {log_file=}'
    with open(log_file, 'r') as f:
        c = f.read()
    assert "SART" in c, f'{log_file=} is not a SART log file'
    if '\nTraining\n' in c:
        return 'training'
    elif '\nExperiment\n' in c:
        return 'experiment'
    else:
        raise ValueError('could not determine SART log file type!')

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
    known_type = config.trigger_setup.get(lab_id)
    if known_type:
        return known_type

    # I don't have the full list available right now, so here's some logic to
    # infer the trigger setup from the raw file itself.

    annotations = filter_annotations(raw.annotations)

    if len(annotations)>2:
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


def check_eeg_minimal_requirements(raw, condition=None):
    """check that minimal channels are present, etc

    Checks a recording against the minimum setup of the study protocol (1.6,
    section 2), which config holds: the nine scalp positions, two EOG, one
    chin EMG, both mastoids as reference, and a sampling rate of 512 Hz. With
    a condition, the length of the recording is checked as well.

    Every lab names its channels differently ('Fz', 'EEG Fz-M2', 'Fz_1'), so
    the names are harmonized with utils.map_to_standard_montage, the same way
    the data report does it for its topography. The mastoids are matched on
    the whole name instead: a lab can have them as their own channel (A1/A2)
    or only as the reference of a bipolar name (F3-M2), and the harmonization
    drops that reference.

    Parameters
    ----------
    raw : mne.io.Raw
        The recording to check.
    condition : str, optional
        'SART' or 'SLEEP'. Only used for the length of the recording, which
        is skipped if the condition is not known.

    Returns
    -------
    problems : list
        (level, message) for everything that does not meet the protocol, so
        the caller can log it. Empty if the recording is as it should be.
    summary : str
        What was found, for the log.
    """
    names = raw.ch_names
    labels = set(utils.map_to_standard_montage(names).values())
    problems = []

    if (missing:=[ch for ch in config.required_eeg if ch not in labels]):
        problems += [('error', f'{len(missing)} required EEG channel(s) missing: '
                               f'{missing}. Found {sorted(labels)}')]

    # every token of every name, to find the mastoids of both sides
    tokens = {tok.upper() for ch in names
              for tok in re.split(r'[^A-Za-z0-9]+', ch) if tok}
    if (sides:=[side for side, mastoids in
                [('left', config.mastoids_left), ('right', config.mastoids_right)]
                if not mastoids & tokens]):
        problems += [('error', f'no {" and no ".join(sides)} mastoid in {names}, '
                               f'the protocol asks for both as reference')]

    # by channel type where data_loading set one, else by name
    types = raw.get_channel_types()
    n_eog = types.count('eog') or len([c for c in names if 'EOG' in c.upper()])
    n_emg = types.count('emg') or len([c for c in names if 'EMG' in c.upper()
                                       or 'CHIN' in c.upper()])
    if n_eog < config.required_eog:
        problems += [('error', f'{n_eog} EOG channel(s), the protocol asks for '
                               f'{config.required_eog} (horizontal + vertical)')]
    if n_emg < config.required_emg:
        problems += [('error', f'{n_emg} chin EMG channel(s), the protocol asks '
                               f'for {config.required_emg}')]

    # more than 512 Hz is fine, we can always resample down
    sfreq = raw.info['sfreq']
    if sfreq < config.required_sfreq:
        problems += [('error', f'sampled at {sfreq:.0f} Hz, the protocol asks for '
                               f'{config.required_sfreq} Hz and we cannot get the '
                               f'rest back')]

    # a short recording was aborted, or is only a part of the session. Only a
    # warning: a recording can be short for a good reason, and it is still data
    minutes = raw.times[-1] / 60
    if (min_duration:=config.min_duration.get(condition)) and minutes < min_duration:
        problems += [('warning', f'only {minutes:.0f} minutes long, a {condition} '
                                 f'should be at least {min_duration} minutes. Was it '
                                 f'stopped early, or is this one part of several?')]

    summary = (f'channels: {len(labels)} on the montage, {n_eog} EOG, '
               f'{n_emg} EMG at {sfreq:.0f} Hz, {minutes:.0f} minutes long')
    return problems, summary



def check_log_is_as_expected(log_file, lab_id, subj_id, condition):
    """checks that the log files contain what we expect they should contain

    1. loads the anticlust csv file and checks if the log files match the values
    2. checks that 75 control sounds are played in SART and each other thrice"""

    assert isinstance(log_file, (str, os.PathLike)), f'must supply SART experiment or SLEEP log, {log_file=}'

    csv_file = config.nextcloud_dir / f'{lab_id}/stimulation_files/{lab_id}_{subj_id}_anticlust.csv'
    assert csv_file.exists(), f'Fatal: Anticlust file not found! {csv_file=}'
    df = pd.read_csv(csv_file)

    extrac_num = lambda x: int(''.join([s for s in x if s.isdigit()]))
    cues = df[df.stim_type=='cue'].filename.map(extrac_num).values

    if condition=='SART':
        df_trig = log_to_triggers(log_file, condition)
        mask = df_trig.name.map(lambda x: x.startswith('sound') and not 'control' in x)
        df_trig_filt = df_trig[mask]

        # check all values of log file are in the anticlust file
        for code in df_trig_filt.code.values:
            assert code-128 in cues, f'code in log that is not in anticlust! {code=}, {cues=}'

        # check all values of anticlust file are in the log file
        for cue in cues:
            assert cue+128 in df_trig_filt.code.values, f'anticlust cue that is not in log! {cue=}, {cues=}'

        assert (num_ctrl:=sum(df_trig.code==227))==75, \
            f'fewer control sounds than expected! {num_ctrl=}'

        u, c = np.unique(df_trig_filt.code, return_counts=True)
        mapping = dict(zip(u, c))
        assert set(mapping.values())==set([3]), 'number of triggers not as expected! {mapping=}'

    elif condition=='SLEEP':
        df_trig = log_to_triggers(log_file, condition)
        mask = df_trig.name.map(lambda x: x.startswith('sound') and not 'control' in x)
        df_trig_filt = df_trig[mask]

        # check all values of log file are in the anticlust file
        for code in df_trig_filt.code.values:
            assert code-128 in cues, f'code in log that is not in anticlust! {code=}, {cues=}'
        # there's no other check possible, as there's no upper or lower
        # limit of how many times the triggers were sent.

def sort_log_files(log_files):
    """put log file(s) into the order in which they were recorded

    A SART has two log files (training, then experiment) and their triggers
    only line up with the annotations if they are read in that order. The
    file name carries the timestamp, so sorting by it is sorting by time.

    Every place that turns log files into triggers goes through here, so that
    the annotations that get built and the annotations that get checked can
    never end up in a different order.

    Parameters
    ----------
    log_files : str | Path | list
        One log file or several. A single one is wrapped in a list.

    Returns
    -------
    list
        The log files, sorted by their file name.
    """
    if not isinstance(log_files, (list, tuple)):
        log_files = [log_files]
    return sorted(log_files, key=lambda f: Path(f).name)


def check_annotations_to_logfiles(annotations, log_files, condition, raise_err=False):
    """given the annotations of a recording, check them against the log files

    annotations can come from raw.annotations, or straight from
    annotations_from_triggers() / annotations_from_single_value_triggers()
    before they are applied to a raw."""
    # only extract trigger-relevant annotations
    annotations = filter_annotations(annotations)
    # same order as the functions that build the annotations use, else the
    # order check below fails on a SART for no reason at all
    log_files = sort_log_files(log_files)
    msg = ["Annotations <-> log files check"]

    if condition=='SLEEP':
        df = log_to_triggers(log_files[0], condition)
    if condition=='SART':
        df = pd.concat([log_to_triggers(f, condition) for f in log_files],
                       ignore_index=True)
    # the annotations were built without the trailing triggers whose TRIGGER
    # line was lost, so judge the log by the same rule, else every recording
    # with one of those looks like it is missing a trigger
    df = drop_unconfirmed_tail(df, len(annotations))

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

    # 'TRIGGER 1' is the long marker pulse that MATLAB sends when the lab has
    # a force_value configured: sendTrigger() logs trigger_orig, which is then
    # the force_value and not the real code. It always marks experiment start
    # and then end, but it does not have to be the first trigger of the file -
    # a SOUNDTEST can come before it. Rewrite the occurrences in the order they
    # appear. Not every lab uses force_value (C16 writes TRIGGER 254/255
    # itself), so finding none of them is perfectly normal
    real_codes = [254, 255]
    for i, line in enumerate(lines):
        if line.strip().endswith('TRIGGER 1'):
            assert len(real_codes)>0, 'TRIGGER 1 sent more than twice! Unexpected.'
            lines[i] = line.replace('TRIGGER 1', f'TRIGGER {real_codes.pop(0)}')

    if "TRIGGER" in log:
        df = _extract_triggers_TRIGGER(lines, condition)
        if condition=="SLEEP":
            df2 = _extract_triggers_sleep_legacy(lines, ignore_TRIGGER=True)
        elif condition=="SART":
            df2 = _extract_triggers_sart_legacy(lines, ignore_TRIGGER=True)

        # A SART break writes one 'BREAK %03d' line but sends two triggers: 6
        # when the break screen appears and 7 when the participant presses
        # space to resume. The resume has no line of its own, so the legacy
        # parser can never produce a 7 and it is left out of the comparison.
        # A SLEEP log does have one (STARTSTIM -> 7) and the GUI sends it, so
        # there both sides carry it and nothing may be dropped
        new = df[df.code!=7].code.values if condition=='SART' else df.code.values
        old = df2.code.values
        df['from_log_only'] = False

        # sendTrigger() prints its line only after WaitSecs(duration), and the
        # GUI writes END and then exits - so the pulse of the last trigger can
        # reach the amplifier without its TRIGGER line ever landing in the
        # file. The legacy side then knows about a trailing trigger that the
        # TRIGGER side does not (C06_A24P57: 3 pulses, 2 TRIGGER lines), but
        # sometimes that trigger really was never sent (C06_1J5NWT: 139 and
        # 139). Only the recording can tell the two apart, so keep it as an
        # unconfirmed candidate here and let the caller decide by pulse count
        tail = df2.iloc[:0]
        if len(old)>len(new) and np.array_equal(old[:len(new)], new):
            tail = df2.iloc[len(new):]
            old = old[:len(new)]

        # the two schemas can still disagree about the order of two triggers
        # that are milliseconds apart: the legacy one reads the descriptive
        # lines, which sendTrigger writes before the trigger for a digit but
        # after it for a cue, so a neighbouring pair can come out transposed.
        # Both describe the same two events, so undo such a swap rather than
        # fail over it. Anything else stays and is reported below
        if len(new)==len(old):
            new = new.copy()
            for i in range(len(new)-1):
                if new[i]!=old[i] and new[i]==old[i+1] and new[i+1]==old[i]:
                    new[i], new[i+1] = new[i+1], new[i]

        diff = DeepDiff(new, old)
        assert diff=={}, f'sanity check failed for comparing legacy vs new log file coding schema! {diff=}'

        if len(tail):
            logger.info(f'{Path(log_file).name}: {len(tail)} trigger(s) '
                        f'{list(tail.code.values)} are in the log but have no '
                        f'TRIGGER line, keeping as unconfirmed')
            tail = tail[['time', 'code', 'name']].assign(from_log_only=True)
            df = pd.concat([df, tail], ignore_index=True)
    else:
        if condition=="SLEEP":
            df =_extract_triggers_sleep_legacy(lines)
        elif condition=="SART":
            df = _extract_triggers_sart_legacy(lines)
    return df


def drop_unconfirmed_tail(df, n_available):
    """drop trailing log-only triggers until they fit what the recording has

    log_to_triggers() marks a trailing trigger that only the descriptive lines
    know about with from_log_only=True: its TRIGGER line was lost because the
    log was closed before sendTrigger() got to print it. Whether the pulse
    really reached the amplifier can only be decided against the recording, so
    it is decided here, wherever the number of pulses is known.

    Only the tail is treated as optional. A trigger missing in the middle is a
    different problem and stays, so the caller still fails on it.

    Parameters
    ----------
    df : pd.DataFrame
        Triggers from log_to_triggers().
    n_available : int
        How many triggers the recording actually has (pulses, or annotations).

    Returns
    -------
    pd.DataFrame
        df, with as many unconfirmed trailing triggers removed as needed.
    """
    while (len(df) > n_available and len(df)
           and df.iloc[-1].get('from_log_only', False)):
        logger.info(f'dropping unconfirmed trailing trigger {df.iloc[-1].code} '
                    f'at {df.iloc[-1].time:.3f}s: the log has it but the '
                    f'recording has only {n_available} trigger(s)')
        df = df.iloc[:-1]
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

    # the TRIGGER lines are not always in the order they were sent. MATLAB
    # sendTrigger() takes its timestamp right before writing to the port, but
    # prints the line only after WaitSecs(trigger_duration). The cues run in a
    # timer callback that interrupts the main loop during exactly that wait, so
    # a cue can print its line before the digit that was actually sent first:
    #     [  199.245] NON-TARGET DIGIT 028 (5)
    #     [  199.250] TRIGGER 227      <- cue, sent second, printed first
    #     [  199.268] STIM 99 (s34.wav - control sound)
    #     [  199.245] TRIGGER 32       <- digit, sent first, printed last
    # The timestamps stay true (the amplifier sees the port writes in that
    # order), only the line order does not - so sort by time, not by position
    df = df.sort_values('time', kind='stable').reset_index(drop=True)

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
        no_trigger = ["START ", "BGVOL", "STIMVOL", "SLEEPDURATION", "ABORTED"]
        if any([name.startswith(x) for x in no_trigger]):
            continue

        # for comparison reasons, we can also parse these, but ignore TRIGGER
        if ignore_TRIGGER and "TRIGGER" in line:
            continue

        mapping = {"BACKGROUNDTESTON": 8,
                   "BACKGROUNDTESTOFF": 9,
                   "SOUNDTEST": 10,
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
    # the lines are not always in the order the events happened, see the note
    # in _extract_triggers_TRIGGER. Sort by time here too: for a log file that
    # has no TRIGGER lines at all this is the only trigger source there is, so
    # nothing downstream could catch a transposed pair
    df = df.sort_values('time', kind='stable').reset_index(drop=True)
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
    # same as above: sort by time, the lines can be printed out of order
    df = df.sort_values('time', kind='stable').reset_index(drop=True)
    df['name'] = df.code.apply(lambda x: config.trigger_map_sart[x])
    return df

def _annotation2code(annotation):
    """for a raw.annotation[0], return the trigger code
    this function might need adaptation for all the different systems.
    Most brainvision systems have a 'Stimulus/SXXX' standard, but other
    systems might do it differently, that needs to be implemented here then.
    """
    desc = str(annotation['description'])
    numbers = re.findall(r'\d+', desc)
    # some recorders write 'Stimulus/S 32', others 'Stimulus/s32' (C04), so
    # the case of the S says nothing and must not decide whether we can read it
    assert desc.upper().startswith('STIMULUS/S'), f'{desc=}'  # probably only valid for BrainVision
    assert len(numbers)==1
    return int(numbers[0])

# annotations that the recorder writes by itself and that are no trigger of
# the experiment. Everything here is dropped before the annotations are
# compared with the log file:
#   Comment/*     - notes typed by the operator during the recording
#   Marker/*      - e.g. 'Marker/Impedance', an impedance check (C04)
#   New Segment*  - written by BrainVision at the start of every segment

def filter_annotations(annotations, ignore=["Comment/*", "Marker/*", "New Segment*"]):
    """filter annotations such that non-trigger annotations are removed

    Takes and returns an mne.Annotations (a list of annotations works as
    input, too), so the result can go straight into raw.set_annotations()
    or into check_annotations_to_logfiles().

    Matching is case-insensitive, because the labs do not agree on the case
    of these descriptions any more than on anything else.
    """
    ignore = [p.upper() for p in ignore]
    kept = [annot for annot in annotations
            if not any([fnmatch(str(annot['description']).upper(), p)
                        for p in ignore])]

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
    log_files = sort_log_files(log_files)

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
    expected = pd.concat([log_to_triggers(f, condition) for f in log_files],
                         ignore_index=True)
    # a trailing trigger whose TRIGGER line was lost is only real if the
    # recording has a pulse for it, see drop_unconfirmed_tail()
    expected = drop_unconfirmed_tail(expected, len(events))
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
    # both log files of a SART start near zero, so their order defines which
    # segment of pulses they belong to. The timestamp in the name gives it.
    log_files = sort_log_files(log_files)

    sfreq = raw.info['sfreq']
    # consecutive='increasing' (the default), NOT False: with False mne only
    # takes a pulse that returns to zero before the next one starts, and C06's
    # pulses are one sample long with 1/2 flanks either side, so False finds
    # nothing at all. shortest_event=1 for the same reason - 72 of C06's 74
    # pulses are shorter than the 3 samples that min_samples used to demand
    events = mne.find_events(raw, stim_channel=stim_channel, shortest_event=1,
                             min_duration=0, verbose='error')

    dfs = [log_to_triggers(log_file, condition) for log_file in log_files]
    # the last log file can end on a trigger whose TRIGGER line was lost. The
    # recording is what decides whether that pulse exists, so trim here
    dfs[-1] = drop_unconfirmed_tail(dfs[-1],
                                    len(events) - sum(map(len, dfs[:-1])))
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
    def __init__(self, eeg_file, run_checks=False):
        assert isinstance(eeg_file, (str, os.PathLike)), 'must supply a Path or str'
        # this is the recording filename, full path, e.g. "xx/xx/recording.edf"
        self.eeg_file = Path(eeg_file)  # e.g .vhdr/edf/fif file
        self.log_files = []   # place found log_file(s) into this
        self.mat_files = []   # this contains the .mat output file(s)
        self.extra_files = []  # any extra files that we DO want copied
        self.other_files = [] # any file that is not log/mat. should be empty
        self.vhdr_data = None   # only used for Brainvision format
        self.vhdr_marker = None # only used for Brainvision format
        # lab_id, subj_id and condition are cached_propertys, inferred from
        # the file name on first use
        self.raw = None          # filled by check_valid_eeg_file()
        self.annotations = None  # filled by check_annotations()

        # here we collect all messages emitted via self.log()
        self.logs = {'info': [], 'warning': [], 'error': []}
        self.verified = False  # will be true if all tests passed

        # collect all auxiliary files that share lab_id+subj_id
        self.list_sidecars()

        # step 3:
        if run_checks:
            self.run_checks()


    def run_checks(self):
        """run every check, in the order in which they build on each other

        Each check reports its own problems into self.logs and catches its own
        exceptions, so nothing raises out of here: a recording always ends
        with a report that send_logs() can deliver, however badly it went.
        Each one returns whether the checks after it can still run.
        """
        for check in [self.check_not_copied_yet, self.check_eeg_file,
                      self.check_channels_present, self.check_sidecars,
                      self.check_logfiles, self.check_annotations]:
            # check False means the following checks cannot run
            if not check():
                break
        self.verified = not self.logs['error']


    def check_not_copied_yet(self):
        """the recording must not be in the permanent storage already

        A second copy would either duplicate the recording under another
        name, or overwrite what is there. If it is the very same file, this
        is a re-scan of an upload that was handled before.
        """
        try:
            if self.location=='flstorage' or config.data_dir is None:
                return True  # already there, or this machine cannot look
            existing = config.data_dir / self.lab_id / self.subj_id / self.eeg_file.name
            if not existing.exists():
                return True
            same = (misc.hash_file(existing, use_cache=True) ==
                    misc.hash_file(self.eeg_file, use_cache=True))
            self.log('error', f'recording already exists! {existing} is '
                              f'{"the same file (hash-checked)" if same else "a DIFFERENT file"}, '
                              f'do not copy it a second time')
        except Exception as e:
            self.log('error', f'could not look for an earlier copy: {e!r}')
        return False

    def check_eeg_file(self):
        """the recording must load, else no other check can run"""
        try:
            self.log('info', f'checking {self.eeg_file.name} ({self.condition}, '
                             f'currently on {self.location})')
            # brainvision recordings are useless without their companions
            if self.eeg_file.suffix.lower()=='.vhdr':
                if self.vhdr_data is None:
                    self.log('error', f'No EEG/DAT file for {self.eeg_file.name}, needs to be uploaded!')
                if self.vhdr_marker is None:
                    self.log('error', f'No VMRK file for {self.eeg_file.name}, needs to be uploaded!')
            self.raw = data_loading.load_raw(self.eeg_file, lab_id=self.lab_id,
                                             load_unknown_labs=False)


        except Exception as e:
            # the message, not its repr: check_chs_against_mapping builds a
            # multi-line one, and repr() would turn every line break into a
            # literal '\n' and squash it into one unreadable line
            self.log('error', f'could not load this recording. '
                              f'{type(e).__name__}: {e}')
            return False
        self.log('info', f'[OK] loaded {self.raw.times[-1]/60:.1f} min, {len(self.raw.ch_names)} '
                         f'channels at {self.raw.info["sfreq"]:.0f} Hz')
        return True


    def check_channels_present(self):
        """2. the recording must hold the minimum setup of the protocol

        See check_eeg_minimal_requirements() for what that is. Never stops the
        checks: a missing channel says nothing about the triggers.
        """
        try:
            problems, summary = check_eeg_minimal_requirements(self.raw, self.condition)
        except Exception as e:
            self.log('error', f'the channels could not be verified: {e!r}')
            return True
        for level, msg in problems:
            self.log(level, msg)
        self.log('info', f'[OK] {summary}')
        return True

    def check_sidecars(self):
        """3. the log/mat files must be there, and only the ones we expect

        Says whether a file is missing or superfluous, as the fix differs.
        Only a wrong number of log files stops the checks after this one, a
        wrong number of mat files is reported and we go on.
        """
        # how many sidecars this condition normally has
        expected = {'SART': {'log': 2, 'mat': 2},
                    'SLEEP': {'log': 1, 'mat': 0}}[self.condition]
        # counts that are unusual but fine: reported as a warning instead of
        # an error, so the recording still verifies and still gets copied. A
        # SLEEP has no .mat of its own, but some labs' sleepstim GUI writes
        # one anyway - that is worth a note, not worth refusing the recording
        tolerated = {'SART': {},
                     'SLEEP': {'mat': {1}}}[self.condition]
        found = {'log': self.log_files, 'mat': self.mat_files}
        n_errors = len(self.logs['error'])  # to not claim [OK] after an error
        try:
            for kind, n_expected in expected.items():
                n_found = len(found[kind])
                names = [f.name for f in found[kind]]
                if n_found==n_expected:
                    continue
                if n_found in tolerated.get(kind, ()):
                    self.log('warning', f'{n_found} .{kind} file(s) for {self.condition}, '
                                        f'normally there are {n_expected}: {names}. '
                                        f'Keeping and copying it, but have a look')
                    continue
                todo = ('upload the missing one(s)' if n_found<n_expected
                        else 'remove the superfluous one(s) manually')
                self.log('error', f'expected {n_expected} .{kind} file(s) for {self.condition}, '
                                  f'got {n_found}: {names}. Please {todo}')
            for log_file in self.log_files:
                sanity_check_is_correct_log_file(log_file, self.lab_id, self.subj_id, self.condition)
        except Exception as e:
            self.log('error', f'the sidecar files could not be verified: {e!r}')
            return False
        if len(self.logs['error'])==n_errors:  # a warning is still an OK result
            self.log('info', f'[OK] sidecars: {len(self.log_files)} log and '
                             f'{len(self.mat_files)} mat file(s)')
        return len(self.log_files)==expected['log']


    def check_logfiles(self):
        """4. the experiment log must match the anticlust file of this subject

        Never stops the checks: the annotations can be built and verified
        even if the log holds the wrong stimuli.
        """
        try:
            if self.condition=='SART':  # a SART also has a training log
                log_file = next(f for f in self.log_files if infer_SART_log(f)=='experiment')
            elif self.condition=='SLEEP':
                log_file = self.log_files[0]
            check_log_is_as_expected(log_file, self.lab_id, self.subj_id, self.condition)
        except Exception as e:
            self.log('error', f'the log files do not hold what we expect: {e!r}')
            return True
        self.log('info', f'[OK] {Path(log_file).name} matches the anticlust file')
        return True


    def check_annotations(self):
        """5. get the annotations, verify them against the log, save them

        The annotations are saved next to the recording and marked for
        copying, so that the triggers survive without the recording's own
        format and without a second parse of the log files.
        """
        try:
            setup = infer_trigger_setup(self.raw, self.lab_id)
            if setup=='annotations':  # already there, only the comments must go
                self.annotations = filter_annotations(self.raw.annotations)
            elif setup=='single-value':
                self.annotations = annotations_from_single_value_triggers(self.raw, self.log_files, self.condition)
            elif setup=='trigger-channel':
                self.annotations = annotations_from_triggers(self.raw, self.log_files, self.condition)
            else:
                raise ValueError(f'unexpected {setup=}')
            self.log('info', f'[OK] got {len(self.annotations)} annotations from '
                             f'the {setup} of this lab')

            report = check_annotations_to_logfiles(self.annotations, self.log_files, self.condition)
            if 'ERROR' in report:
                self.log('error', f'annotations do not match the log files:\n{report}')
            else:
                self.log('info', '[OK] annotations agree with the log file(s) in '
                                 'number, in counts per trigger and in order')

            annot_file = self.eeg_file.with_name(f'{self.eeg_file.stem}_annot.fif')
            self.annotations.save(annot_file, overwrite=True, verbose='ERROR')
            if annot_file not in self.extra_files:
                self.extra_files += [annot_file]
        except Exception as e:
            self.log('error', f'could not check the annotations: {e!r}')
            return False
        return True


    @cached_property
    def lab_id(self):
        """e.g. C05, inferred from the recording file name"""
        return infer_lab_id(self.eeg_file)

    @cached_property
    def subj_id(self):
        """e.g. A2G15X, inferred from the recording file name"""
        return infer_participant_id(self.eeg_file)

    @cached_property
    def condition(self):
        """either "SART" or "SLEEP", inferred from the recording file name"""
        sidecars = self.log_files + self.mat_files + self.extra_files + self.other_files
        condition = infer_condition(self.eeg_file, sidecars=sidecars)
        assert condition in ["SLEEP", "SART"]
        return condition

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
        """e.g. RawRecording(C05/A2G15X - SLEEP - 2 error(s), 1 warning(s))"""
        counts = []
        if (n_errors:=len(self.logs['error'])):
            counts += [f'{n_errors} error(s)']
        if (n_warnings:=len(self.logs['warning'])):
            counts += [f'{n_warnings} warning(s)']
        # verified means no errors, but there can still be warnings to show
        if self.verified:
            counts.insert(0, 'all tests passed')
        status = f' - {", ".join(counts)}' if counts else ''

        # a repr must not raise. the condition is inferred lazily, so it can
        # still fail here for a file that we could not make sense of at all
        try:
            return f'RawRecording({self.file_id} - {self.condition}{status})'
        except Exception:
            return f'RawRecording({self.eeg_file.name} - unknown{status})'

    def log(self, level, msg):
        """collect an info/warning/error, and write it to console and log file

        The message is stored in self.logs[level] and written out immediately,
        but *not* sent to telegram - call send_logs() for that. Only warnings
        and errors ever go to telegram, info stays in the log.

        Returns the (prefixed) message so it can double as an assertion
        message, e.g. `assert cond, self.log('error', '...')`: since Python
        only evaluates the assert message on failure, log runs exactly when
        the assertion trips, recording it before the AssertionError is raised.

        Parameters
        ----------
        level : str
            'info', 'warn'/'warning' or 'error'. Use 'info' to record that a
            check ran and what it found, so the log shows what was verified
            and not only what went wrong.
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
        """send new warnings and errors to telegram, and record everything

        The record at config.nextcloud_dir/automatization-problems.json holds
        {file_id: {last_update, info, warning, error}} for every recording
        that was checked. It is the central list of what is wrong with the
        data, and it is also what decides what is new: a message that is in
        the record was reported before and is not sent a second time.

        The info messages go into the record but never to telegram: they say
        which checks ran, which is not worth a notification.

        Parameters
        ----------
        force : bool
            If True, send everything again, even if it was sent before.

        Returns
        -------
        list
            The messages that were actually sent.
        """
        problems_file = config.nextcloud_dir / 'automatization-problems.json'
        record = utils.load_json(problems_file, default={})

        # what we reported for this file before. Only the levels, as
        # 'last_update' is no level. An entry used to be a dict with its own
        # timestamp, take the message out of those
        known = {level: [e['msg'] if isinstance(e, dict) else e for e in entries]
                 for level, entries in record.get(self.file_id, {}).items()
                 if level in self.logs}

        # the file_id is the key of the record, so it does not belong in
        # every single message as well
        strip = lambda msg: msg.removeprefix(f'[{self.file_id}] ')
        collected = {level: [strip(msg) for msg in msgs]
                     for level, msgs in self.logs.items()}

        # the record keeps everything, the new messages of this run go out
        record[self.file_id] = {
            'last_update': time.strftime('%Y-%m-%d %H:%M:%S'),
            **{level: known.get(level, []) + [m for m in msgs
                                              if m not in known.get(level, [])]
               for level, msgs in collected.items()}}
        with open(problems_file, 'w') as f:
            json.dump(record, f, indent=2, ensure_ascii=False)

        to_send = [f'{level.upper()}: {msg}' for level in ('error', 'warning')
                   for msg in collected[level]
                   if force or msg not in known.get(level, [])]
        if not to_send:
            return []

        # the file_id stays a readable bold heading, the messages go into a
        # code block: they are multi-line and contain paths, channel lists and
        # the trigger diff, which only line up in monospace. send_message
        # escapes and chunks them, and repeats the heading on each chunk
        telegram_utils.send_message('\n'.join(to_send), title=self.file_id)
        return to_send

    def list_sidecars(self):
        """match all files in the recording's folder that share the same
        lab id and subj id, and classify them into log files / mat files.

        files that we made ourselves (the annotations and the report) go into
        extra_files, so they are copied along and do not raise a warning.
        leftover files that are none of the above are put into other_files
        and trigger a warning"""
        folder = Path(self.eeg_file).parent
        sidecars = misc.list_files(folder, patterns=f'*{self.subj_id}*', as_path=True)

        log_files, mat_files, extra_files, other_files = [], [], [], []
        for file in sidecars:
            suffix = file.suffix.lower()
            if str(file) == str(self.eeg_file):
                continue
            elif suffix == '.log':
                log_files += [file]
            elif suffix == '.mat':
                mat_files += [file]
            # our own output. before the multipart check below, else the
            # annotations of a .fif recording look like a second recording
            elif file.name.endswith('_annot.fif') or suffix == '.html':
                extra_files += [file]
            elif suffix in ('.eeg', '.dat'):  # Brainvision data companion
                self.vhdr_data = file
            elif suffix == '.vmrk':            # Brainvision marker companion
                self.vhdr_marker = file
            elif suffix == self.eeg_file.suffix.lower():
                self.log('error', f'Multipart file detected? {file=} please manually merge and scan again')
            else:
                other_files += [file]

        # sorted, so that self.log_files is already in recording order for
        # everyone who reads it, not only for those who sort it themselves
        self.log_files = sort_log_files(log_files)
        self.mat_files = mat_files
        self.extra_files = extra_files
        self.other_files = other_files

        if other_files:
            self.log('warning', f'unexpected sidecar files found: {other_files}, please look and remove manually')
        return sidecars


    def create_report(self, open_browser=False):
        """build the HTML data report for this recording"""
        import create_report  # local import to avoid circular import
        return create_report.create_report(self.eeg_file, result=self,
                                            open_browser=open_browser,
                                            verbose=False)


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
