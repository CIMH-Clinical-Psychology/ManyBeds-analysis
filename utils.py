# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 2026

@author: simon.kern

Utilities for the ManyBeds analysis.

The recordings come from many different labs and do not contain digitized
electrode positions. Channels are usually stored in referenced/bipolar form,
e.g. 'EEG P7-CPz', 'EEG Cz-A2', 'EEG O1-M2' or 'Fz_1'. To draw topographies we
extract the *active* electrode label from each channel name and match it
against a standard 10-05 montage.
"""
import re
import mne
import json
from pathlib import Path

# old 10-20 labels -> modern 10-10/10-05 equivalents used by MNE montages
_ALIASES = {
    'T3': 'T7',
    'T4': 'T8',
    'T5': 'P7',
    'T6': 'P8',
}

# recording-type prefixes that may precede an electrode label
_PREFIXES = ('HPEEG', 'EEG')


def _extract_label(ch_name):
    """Extract the active electrode label from a (possibly messy) channel name.

    Handles forms like 'EEG P7-CPz' -> 'P7', 'EEG Cz-A2' -> 'Cz',
    'Fz_1' -> 'Fz', 'HPEEG P7-CPz' -> 'P7', 'Fpz' -> 'Fpz'.

    Parameters
    ----------
    ch_name : str
        Raw channel name.

    Returns
    -------
    str
        The candidate electrode label (not yet validated against a montage).
    """
    name = ch_name.strip()

    # drop a leading recording-type prefix (e.g. 'EEG ', 'HPEEG ')
    for pref in _PREFIXES:
        if name.upper().startswith(pref):
            name = name[len(pref):].strip()
            break

    # bipolar / referenced 'active-reference' -> keep the active electrode
    name = name.split('-')[0].strip()

    # drop a trailing duplicate suffix like '_1', '_2'
    name = re.sub(r'_\d+$', '', name)

    # keep only the first whitespace-separated token (e.g. 'EOG LOC' -> 'EOG')
    tokens = name.split()
    return tokens[0] if tokens else name


def _as_ch_names(obj):
    """Return a list of channel names from a list, Info or Raw."""
    if isinstance(obj, mne.io.BaseRaw):
        return list(obj.ch_names)
    if isinstance(obj, mne.Info):
        return list(obj['ch_names'])
    return list(obj)


def map_to_standard_montage(ch_names, montage='standard_1005'):
    """Match channel names to electrode labels on a standard montage.

    Parameters
    ----------
    ch_names : list of str | mne.Info | mne.io.BaseRaw
        Channel names to map, or an object carrying them.
    montage : str
        Name of the standard montage to match against, see
        ``mne.channels.get_builtin_montages()``. Defaults to 'standard_1005',
        a superset of the 10-20/10-10/10-05 systems (covers e.g. a 64ch setup).

    Returns
    -------
    mapping : dict
        ``{original_channel_name: standard_electrode_label}`` for every channel
        whose active electrode could be matched to a montage position.
        Channels without a match (EOG, EMG, ECG, triggers, mastoid refs, ...)
        are omitted.
    """
    ch_names = _as_ch_names(ch_names)

    std = mne.channels.make_standard_montage(montage)
    # uppercased standard label -> canonical (case-correct) label
    lookup = {name.upper(): name for name in std.ch_names}

    mapping = {}
    for ch in ch_names:
        key = _extract_label(ch).upper()
        key = _ALIASES.get(key, key)
        if key in lookup:
            mapping[ch] = lookup[key]
    return mapping


def make_montage(ch_names, montage='standard_1005'):
    """Build a DigMontage assigning standard positions to matched channels.

    The returned montage is keyed by the *original* channel names, so it can be
    applied directly::

        mont = utils.make_montage(raw)
        raw.set_montage(mont, on_missing='ignore')

    Parameters
    ----------
    ch_names : list of str | mne.Info | mne.io.BaseRaw
        Channel names to position, or an object carrying them.
    montage : str
        Name of the standard montage to take positions from.

    Returns
    -------
    mne.channels.DigMontage
        Montage containing only the channels that could be matched by name.
    """
    std = mne.channels.make_standard_montage(montage)
    std_pos = std.get_positions()['ch_pos']

    mapping = map_to_standard_montage(ch_names, montage=montage)
    ch_pos = {orig: std_pos[label] for orig, label in mapping.items()}
    return mne.channels.make_dig_montage(ch_pos=ch_pos, coord_frame='head')


def load_json(json_file, default={}):
    json_file = Path(json_file)
    if not json_file.exists():
        return default
    with open(json_file, 'r') as f:
        content = json.load(f)
    return content
