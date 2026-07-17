#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Jul  8 11:16:53 2026

file with helper functions for checking the data, especially log files

@author: simon.kern
"""
import re
from fnmatch import fnmatch
import config
import difflib
from pathlib import Path
from meg_utils import misc
import pandas as pd
import numpy as np
import warnings
from deepdiff import DeepDiff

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
        sanity_check_log_file(log_file, lab_id, participant_id, condition)
    return log_files

def sanity_check_log_file(log_file, lab_id, participant_id, condition):
    assert isinstance(log_file, str)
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

def check_annotations_to_logfiles(raw, log_files, condition, raise_err=False):
    """given a raw file with annotations, check against log files"""
    assert hasattr(raw, 'annotations')

    # only extract trigger-relevant annotations
    annotations = filter_annotations(raw.annotations)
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
        msg += [f"    -> ERROR: {len(raw.annotations)=} and log {len(df)=}"]
        if raise_err:
         raise ValueError(f'different number of triggers {len(raw.annotations)=} and log {len(df)=}')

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

    # check same order
    msg += ["Same trigger order?"]
    if np.all(df.code.values==annotation_codes):
        msg += ["    -> SAME!"]
    else:
        msg += [f"    -> ERROR: order of log files and annotations is different!"]
    return '\n'.join(msg)

def log_to_triggers(log_file, condition):
    """given a log file, extract the expected triggers"""
    assert isinstance(log_file, str)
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
            df =_extract_triggers_sleep_legacy(lines, condition)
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
    annot_filtered = []
    for annot in annotations:
        if not any([fnmatch(annot['description'], p) for p in ignore]):
            annot_filtered += [annot]
    return annot_filtered
