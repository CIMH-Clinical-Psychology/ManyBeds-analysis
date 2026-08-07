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


def _checks_html(result):
    """the errors, warnings and infos that the checks of a RawRecording left"""
    verdict = ('<b style="color:#2e7d32">all tests passed</b>' if result.verified
               else f'<b style="color:#c62828">{len(result.logs["error"])} error(s)</b>')
    parts = [f'<h3>Checks: {verdict}</h3>']
    colors = {'error': '#c62828', 'warning': '#ef6c00', 'info': '#555'}
    for level in ('error', 'warning', 'info'):
        for msg in result.logs[level]:
            # the file_id prefix is in the report title already
            msg = msg.split('] ', 1)[-1]
            parts += [f'<div style="color:{colors[level]}; font-family:monospace">'
                      f'{level.upper():>7s}: {html.escape(msg)}</div>']
    return '\n'.join(parts).replace('\n', '\n') + '\n'


def _annotations_html(annotations, condition):
    """one table of every trigger, with the name that config gives its code"""
    trigger_map = (config.trigger_map_sart if condition=='SART'
                   else config.trigger_map_sleep)
    counts = Counter(annotations.description)

    rows = []
    for desc, count in sorted(counts.items(), key=lambda x: -x[1]):
        numbers = re.findall(r'\d+', desc)
        name = trigger_map.get(int(numbers[0]), '?') if numbers else '?'
        rows += [f'<tr><td>{html.escape(desc)}</td><td>{name}</td><td>{count}</td></tr>']

    return (f'<details open><summary><h3 style="display:inline">Triggers '
            f'({len(annotations)} total)</h3></summary>\n'
            f'<table class="table table-striped">\n'
            f'<tr><th>Description</th><th>Trigger</th><th>Count</th></tr>\n'
            + '\n'.join(rows) + '\n</table></details>')


def _impedance_html(raw, mapping, montage_chs, pos):
    """impedance table + topography, for the formats that store them

    Only BrainVision and Curry keep the impedances in the header, so this
    returns None for everything else. The limits come from the protocol
    (3.3.2), which differ for passive and for active electrodes - we cannot
    tell from the file which a lab uses, so both limits are marked.
    """
    impedances = getattr(raw, 'impedances', None)
    if not impedances:
        return None

    values = {ch: imp['imp'] for ch, imp in impedances.items()
              if imp.get('imp') is not None and np.isfinite(imp['imp'])}
    if not values:
        return None
    unit = next(iter(impedances.values())).get('imp_unit', 'kOhm')

    # topography of the channels we could place on the head
    img = ''
    on_head = [ch for ch in montage_chs if ch in values]
    if len(on_head) >= 3:
        idx = [montage_chs.index(ch) for ch in on_head]
        fig, ax = plt.subplots(figsize=(4.5, 4))
        with mne.use_log_level('error'):
            im, _ = mne.viz.plot_topomap([values[ch] for ch in on_head], pos[idx],
                                         axes=ax, show=False, cmap='RdYlGn_r',
                                         vlim=(0, max(config.max_impedance_passive,
                                                      max(values[ch] for ch in on_head))),
                                         names=[mapping[ch] for ch in on_head])
        fig.colorbar(im, ax=ax, label=f'impedance [{unit}]')
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        b64 = base64.b64encode(buf.read()).decode('utf-8')
        img = f'<img src="data:image/png;base64,{b64}" style="max-width:100%"/>'

    # one small cell per channel instead of one row, so that a 64 channel cap
    # stays readable next to the head. Worst first, so problems are top left
    passive, active = config.max_impedance_passive, config.max_impedance_active
    cells = []
    for ch, value in sorted(values.items(), key=lambda x: -x[1]):
        color = ('#c62828' if value >= active else
                 '#ef6c00' if value >= passive else '#2e7d32')
        cells += [f'<div style="border-left:3px solid {color}; padding:0 6px">'
                  f'<span style="color:#666">{html.escape(ch)}</span> '
                  f'<b style="color:{color}">{value:.1f}</b></div>']

    legend = ' &nbsp;·&nbsp; '.join(
        [f'<span style="color:#c62828">&#9632;</span> &ge;{active} (active limit)',
         f'<span style="color:#ef6c00">&#9632;</span> &ge;{passive} (passive limit)',
         '<span style="color:#2e7d32">&#9632;</span> ok'])

    n_high = sum(v >= passive for v in values.values())
    return (f'<h3>Impedances in {unit} ({len(values)} channels, {n_high} above '
            f'{passive})</h3>\n'
            f'<p style="color:#666; font-size:12px">{legend}</p>\n'
            f'<div style="display:flex; align-items:flex-start; gap:20px; flex-wrap:wrap">\n'
            f'{img}\n'
            f'<div style="display:grid; grid-template-columns:repeat(auto-fill,minmax(94px,1fr)); '
            f'gap:2px 10px; font-family:monospace; font-size:12px; flex:1; min-width:280px">\n'
            + '\n'.join(cells) + '\n</div></div>')


def create_report(file, result=None, open_browser=True, verbose=True):
    """create a single-file HTML report for a raw EEG file.

    The recording, its annotations and the outcome of every check come from
    a data_checks.RawRecording, so that the report shows exactly what the
    checks saw and nothing is loaded or inferred a second time.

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
    if result.raw is None:  # constructed with run_checks=False, or it failed
        result.run_checks()
    assert result.raw is not None, f'{file} could not be loaded, see {result.logs["error"]}'

    lab_id = result.lab_id
    participant_id = result.subj_id
    condition = result.condition
    raw = result.raw
    fname = Path(file).name

    report = mne.Report(title=f'Data Report: {fname} - {lab_id}/{participant_id} - {condition}', verbose=False)

    # the annotations of the checks, not raw.annotations: for the labs with a
    # trigger channel the recording itself carries none
    annotations = result.annotations if result.annotations is not None else raw.annotations

    # --- how much cueing happened, for a SLEEP recording ---
    # added before everything else so it sits at the top of the report: for a
    # sleep recording this is the number that is looked at first
    if condition=='SLEEP':
        codes = [int(found[0]) for desc in annotations.description
                 if (found:=re.findall(r'\d+', str(desc)))]
        # 227 is 'sound control' and would pass a startswith('sound ') test,
        # so it is counted on its own and taken out of the cues
        cues = Counter(c for c in codes if c!=227 and
                       config.trigger_map_sleep.get(c, '').startswith('sound '))
        n_control = sum(1 for c in codes if c==227)
        rows = ''.join(f'<tr><td>sound {c-128}</td><td>{n}</td></tr>'
                       for c, n in sorted(cues.items()))
        report.add_html(
            f'<h3>Sounds played</h3>'
            f'<table class="table table-striped">'
            f'<tr><th>Kind</th><th>Times played</th><th>Different sounds</th></tr>'
            f'<tr><td>cue sounds</td><td><b>{sum(cues.values())}</b></td>'
            f'<td>{len(cues)}</td></tr>'
            f'<tr><td>control sounds</td><td><b>{n_control}</b></td><td>1</td></tr>'
            f'</table>'
            f'<details><summary>each cue sound on its own</summary>'
            f'<table class="table table-striped">'
            f'<tr><th>Sound</th><th>Times played</th></tr>{rows}</table></details>',
            title='Sounds played')

    # --- Raw overview (PSD + butterfly) ---
    # the psd prints 'Effective window size' and 'Plotting power spectral
    # density' on its own, which says nothing that the report does not show
    with mne.use_log_level('error'):
        report.add_raw(raw, title='Raw Overview', psd=True, butterfly=False)

    # --- What the checks found ---
    report.add_html(_checks_html(result), title='Checks')

    ann_html = _annotations_html(annotations, condition)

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
        with mne.use_log_level('error'):
            raw.set_montage(mont, on_missing='ignore')
            pos = _find_topomap_coords(raw.info, picks=montage_chs)
    else:
        pos = np.empty((0, 2))

    # --- Impedances, only for the formats that store them in the header ---
    # never let this stop the report: the impedances are a nice extra, and
    # every lab writes them a bit differently
    try:
        if (imp_html:=_impedance_html(raw, mapping, montage_chs, pos)):
            report.add_html(imp_html, title='Impedances')
    except Exception as e:
        print(f'could not build the impedance section: {e!r}')

    # pre-render all spectrograms as base64, one worker process per channel.
    sfreq = raw.info['sfreq']
    results = Parallel(n_jobs=-1)(
        delayed(_render_specgram)(ch, raw.get_data(picks=ch).squeeze(), sfreq)
        for ch in tqdm(raw.ch_names, 'creating specgrams', disable=not verbose))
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

    # --- Triggers (placed at the end of the report) ---
    report.add_html(ann_html, title='Triggers')

    # --- Save --
    out_path = Path(file).absolute().with_suffix('.html')
    report.save(out_path, open_browser=open_browser, overwrite=True,
                verbose='error')
    if verbose: print(f'Report saved to {out_path}')
    return out_path


if __name__ == '__main__':
    file = sleep_utils.gui.choose_file(exts=['edf', 'bdf', 'vhdr', 'fif'], default_dir='/zi/flstorage/group_klips/data/data/manybeds_data/eeg_data/')
    create_report(file)
