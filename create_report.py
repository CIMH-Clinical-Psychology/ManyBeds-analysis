# -*- coding: utf-8 -*-
"""
Created on Wed Apr 15 10:40:08 2026

@author: Simon.Kern

Creates a single-file HTML report for a raw EEG file, including:
- annotation counts
- trigger event counts
- per-channel spectrograms

"""
import base64
import html
import re
from io import BytesIO
from pathlib import Path
from collections import Counter

import meg_utils
import mne
import sleep_utils  # pip install git+https://github.com/skjerns/sleep-utils
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
from mne.channels.layout import _find_topomap_coords

import data_loading
import config
import utils
import data_checks


def _render_specgram(ch, data, sfreq):
    """render a single channel spectrogram to a base64 png.

    Kept at module level (not nested) so joblib can pickle it. Each worker
    is fully self-contained (own Agg figure, no shared state) so
    matplotlib's poor multiprocessing/threading behaviour does not apply.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 1, figsize=(10, 3))
    if len(np.unique(data))==1:
        # create tiny pertubations, else the multitaper algorithm complains
        data = data * (1 + (np.random.rand(*data.shape)-0.5)*0.0000000001)
    sleep_utils.specgram_multitaper(data, sfreq=sfreq, title=str(ch), ax=ax)
    fig.tight_layout()
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close(fig)
    buf.seek(0)
    return ch, base64.b64encode(buf.read()).decode('utf-8')


def create_report(file, result=None, open_browser=True):
    """create a single-file HTML report for a raw EEG file.

    Parameters
    ----------
    file : str or Path
        The raw recording file (edf/bdf/vhdr/fif).
    result : data_checks.RawRecording, optional
        A pre-computed RawRecording for this file. If None, one is created.
    open_browser : bool
        Open the saved report in the browser.

    Returns
    -------
    str
        Path of the saved HTML report.
    """
    if result is None:
        result = data_checks.RawRecording(file)

    lab_id = result.lab_id
    participant_id = result.subj_id
    condition = result.condition
    log_files = result.log_files

    raw = data_loading.load_raw(file, lab_id=lab_id)
    fname = Path(file).name

    report = mne.Report(title=f'Data Report: {fname} - {lab_id}/{participant_id} - {condition}', verbose=False)

    # --- Raw overview (PSD + butterfly) ---
    report.add_raw(raw, title='Raw Overview', psd=True, butterfly=False)

    # --- Annotations summary ---
    annotations = raw.annotations
    ann_counts = Counter(annotations.description)
    total = len(annotations)

    msg = data_checks.check_annotations_to_logfiles(annotations, log_files, condition)

    check_html = f'<h3>Log file check</h3>\n<pre>{html.escape(msg)}</pre>'
    report.add_html(check_html, title='Log file check')

    ann_html = f'<details><summary><h3 style="display:inline">Annotations ({total} total)</h3></summary>\n'
    ann_html += '<table class="table table-striped">\n'
    ann_html += '<tr><th>Description</th><th>Count</th></tr>\n'
    for desc, count in sorted(ann_counts.items(), key=lambda x: -x[1]):
        ann_html += f'<tr><td>{desc}</td><td>{count}</td></tr>\n'
    ann_html += '</table></details>'
    # annotations and trigger events are added at the end of the report (see below)

    # --- Events from triggers ---
    try:
        events = mne.find_events(raw, min_duration=3 / raw.info['sfreq'])
        event_counts = Counter(events[:, 2])
        total_events = len(events)

        ev_html = f'<h3>Trigger Events ({total_events} total)</h3>\n<table class="table table-striped">\n'
        ev_html += '<tr><th>Event ID</th><th>Count</th></tr>\n'
        for eid, count in sorted(event_counts.items()):
            ev_html += f'<tr><td>{eid}</td><td>{count}</td></tr>\n'
        ev_html += '</table>'
    except Exception as e:
        ev_html = f'<p>Could not extract trigger events: {e}</p>'

    # --- Interactive topomap + spectrograms ---
    # the files have no digitization: infer positions by matching channel names
    # to a standard montage (e.g. 'EEG P7-CPz' -> P7). Matched channels are placed
    # on the head; the rest (EOG/EMG/ECG/triggers/...) are kept in a grid above it.
    mont = utils.make_montage(raw)
    mapping = utils.map_to_standard_montage(raw)  # {real name -> minimal label}
    montage_chs = [ch for ch in raw.ch_names if ch in mapping]
    unmapped_chs = [ch for ch in raw.ch_names if ch not in mapping]
    has_montage = len(montage_chs) > 0

    if has_montage:
        raw.set_montage(mont, on_missing='ignore')
        pos = _find_topomap_coords(raw.info, picks=montage_chs)
    else:
        pos = np.empty((0, 2))

    # pre-render all spectrograms as base64, one worker process per channel.
    sfreq = raw.info['sfreq']
    results = Parallel(n_jobs=-1)(
        delayed(_render_specgram)(ch, raw.get_data(picks=ch).squeeze(), sfreq)
        for ch in tqdm(raw.ch_names, 'creating specgrams'))
    spectrograms = dict(results)

    # build SVG: a head topomap for the matched channels, with the remaining
    # (unmapped) channels laid out in a grid on the rows above the head.
    svg_w = 460
    cell_w, cell_h = 92, 30          # grid cell size for unmapped channels
    node_r = 8
    top_pad = 12
    head_size = 380

    grid_cols = max(1, int(svg_w // cell_w))
    grid_rows = int(np.ceil(len(unmapped_chs) / grid_cols)) if unmapped_chs else 0
    grid_h = grid_rows * cell_h

    head_cx = svg_w / 2
    head_cy = top_pad + grid_h + 20 + head_size / 2
    svg_h = top_pad + grid_h + 20 + head_size

    # each node: (real_name, display_label, x, y, color)
    nodes = []

    # unmapped channels (EOG/EMG/ECG/triggers/...) -> grid above the head
    for i, ch in enumerate(unmapped_chs):
        col, row = i % grid_cols, i // grid_cols
        x = (col + 0.5) * (svg_w / grid_cols)
        y = top_pad + (row + 0.5) * cell_h
        nodes.append((ch, ch, x, y, '#d98a4a'))

    # matched channels -> positioned on the head (display only the minimal label)
    if has_montage:
        pos_c = pos - pos.mean(axis=0)
        max_r = np.abs(pos_c).max() or 1
        head_r = head_size / 2 - 25
        node_scale = head_r / max_r
        for i, ch in enumerate(montage_chs):
            x = head_cx + pos_c[i, 0] * node_scale
            y = head_cy - pos_c[i, 1] * node_scale   # flip y (SVG y grows down)
            nodes.append((ch, mapping[ch], x, y, '#4a90d9'))

    svg_parts = [
        f'<svg width="{svg_w}" height="{svg_h:.0f}" xmlns="http://www.w3.org/2000/svg">',
    ]
    if has_montage:
        circle_r = head_r + 18
        nose_y = head_cy - circle_r
        svg_parts.append(
            f'<circle cx="{head_cx}" cy="{head_cy:.1f}" r="{circle_r:.1f}" '
            f'fill="none" stroke="#888" stroke-width="2"/>'
        )
        svg_parts.append(
            f'<polyline points="{head_cx-10},{nose_y:.1f} {head_cx},{nose_y-12:.1f} '
            f'{head_cx+10},{nose_y:.1f}" fill="none" stroke="#888" stroke-width="2"/>'
        )

    for ch, label, x, y, color in nodes:
        svg_parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{node_r}" fill="{color}" '
            f'stroke="#fff" stroke-width="1.5" style="cursor:pointer" '
            f'onclick="showSpec(\'{ch}\')" '
            f'onmouseover="this.setAttribute(\'r\',\'{node_r+3}\')" '
            f'onmouseout="this.setAttribute(\'r\',\'{node_r}\')"/>'
        )
        svg_parts.append(
            f'<text x="{x:.1f}" y="{y - 12:.1f}" text-anchor="middle" '
            f'font-size="10" fill="#333" style="pointer-events:none">{label}</text>'
        )

    svg_parts.append('</svg>')
    svg_str = '\n'.join(svg_parts)

    # build JS data object with base64 spectrograms
    js_data = ',\n'.join(f'"{ch}": "{b64}"' for ch, b64 in spectrograms.items())

    first_ch = (montage_chs or unmapped_chs or raw.ch_names)[0]
    interactive_html = f"""
<div style="display:flex; flex-direction:column; align-items:center;">
  <p style="color:#666; margin-bottom:5px;">
    Click a channel to view its spectrogram
    {'(positions inferred from channel names; non-EEG channels shown above the head)' if has_montage else '(no montage match — grid layout)'}
  </p>
  {svg_str}
  <div id="spec-container" style="margin-top:15px; text-align:center;">
    <img id="spec-img" style="max-width:100%;" />
  </div>
</div>
<script>
var specData = {{{js_data}}};
function showSpec(ch) {{
    var img = document.getElementById('spec-img');
    img.src = 'data:image/png;base64,' + specData[ch];
    img.style.display = 'block';
}}
showSpec('{first_ch}');
</script>
"""
    report.add_html(interactive_html, title='Channel Spectrograms')

    # --- Annotations + trigger events (placed at the end of the report) ---
    report.add_html(ann_html, title='Annotations')
    report.add_html(ev_html, title='Trigger Events')

    # --- Save ---
    out_path = str(Path(file).with_suffix('.html'))
    report.save(out_path, open_browser=open_browser, overwrite=True)
    print(f'Report saved to {out_path}')
    return out_path


if __name__ == '__main__':
    file = sleep_utils.gui.choose_file(exts=['edf', 'bdf', 'vhdr', 'fif'], default_dir='/zi/flstorage/group_klips/data/data/manybeds_data/eeg_data/')
    create_report(file)
