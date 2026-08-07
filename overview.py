#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
overview.xlsx: tracks every recording and its processing state.

@author: simon.kern
"""
import time
import hashlib
from pathlib import Path

import openpyxl
from openpyxl.styles import Font

import config
import data_checks


def create_overview_html(force=False, nextcloud_dir=config.nextcloud_dir):
    """build overview.html, one page that links to every data report

    Finds the reports in nextcloud_dir/reports by itself, groups them by lab
    and writes nextcloud_dir/overview.html. The links are relative, so the
    page works by opening it from the synced folder, without a web server.

    Nextcloud keeps a version of every write, so the page is only written
    when the set of reports has changed. The fingerprint of that set is in
    the page itself, as an HTML comment.

    Parameters
    ----------
    force : bool
        Write the page even if no report was added or removed.
    nextcloud_dir : str or Path
        Where reports/ is, and where overview.html goes.

    Returns
    -------
    Path or None
        The page, or None if there was nothing new to write.
    """
    nextcloud_dir = Path(nextcloud_dir)
    reports_dir = nextcloud_dir / 'reports'
    html_file = nextcloud_dir / 'overview.html'

    reports = sorted(reports_dir.glob('*.html')) if reports_dir.is_dir() else []

    # the times are part of the fingerprint as well: a report that was built
    # again is a change, and it has to move up in the list
    fingerprint = hashlib.md5(
        '\n'.join([f'{f.name}{f.stat().st_mtime:.0f}' for f in reports]).encode()).hexdigest()
    marker = f'<!-- reports {fingerprint} -->'
    if not force and html_file.is_file() and marker in html_file.read_text(encoding='utf-8'):
        return None

    # C05_A2G15X_SLEEP.html -> C05, A2G15X, SLEEP. Newest report first.
    # data_checks knows the naming convention, so ask it instead of reading
    # the name a second way here
    entries, labs = [], {}
    for file in reports:
        try:
            lab_id = data_checks.infer_lab_id(file)
            subj_id = data_checks.infer_participant_id(file)
        except Exception:
            # a name that we cannot make sense of. Still show it, so that it
            # does not disappear from the overview without a word
            lab_id, subj_id = 'other', file.stem
        try:
            # this one also asks the export csv of the lab, so it can fail
            # on its own, e.g. while a lab has no csv yet
            condition = data_checks.infer_condition(file)
        except Exception:
            condition = ''
        entries += [(file.stat().st_mtime, lab_id, subj_id, condition, file.name)]
        labs[lab_id] = labs.get(lab_id, 0) + 1
    entries.sort(reverse=True)
    labs = dict(sorted(labs.items()))

    css = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body { margin: 0; padding: 2.5rem 1.5rem 4rem; background: #f6f7f9; color: #1c1e21;
       font: 15px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
header, main, footer { max-width: 1100px; margin: 0 auto; }
h1 { margin: 0 0 .2rem; font-size: 1.7rem; letter-spacing: -.02em; }
header p { margin: 0 0 1.2rem; color: #6b7280; }
.chips { display: flex; flex-wrap: wrap; gap: .5rem; margin-bottom: 2.5rem; }
.chip { display: inline-flex; align-items: center; gap: .4rem; padding: .3rem .7rem;
        border-radius: 999px; text-decoration: none; background: #fff;
        border: 1px solid #e3e6ea; color: #1c1e21; font-size: .85rem; }
.chip b { color: #6b7280; font-weight: 600; }
.chip:hover { border-color: #9aa3ad; }
.grid { display: grid; gap: .6rem; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); }
.card { display: flex; align-items: center; justify-content: space-between; gap: .6rem;
        padding: .7rem .9rem; border-radius: 10px; text-decoration: none; background: #fff;
        border: 1px solid #e3e6ea; color: #1c1e21;
        transition: transform .08s, box-shadow .08s, border-color .08s; }
.card:hover { border-color: #b9c0c8; box-shadow: 0 2px 8px rgba(0,0,0,.07);
              transform: translateY(-1px); }
.who { display: flex; flex-direction: column; gap: .1rem; min-width: 0; }
.meta { display: flex; flex-direction: column; align-items: flex-end; gap: .25rem; }
.lab { font-size: .7rem; letter-spacing: .06em; color: #9aa3ad; }
.subj { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
time { font-size: .72rem; color: #9aa3ad; white-space: nowrap; }
.cond { font-size: .7rem; font-weight: 700; letter-spacing: .05em; padding: .15rem .45rem;
        border-radius: 5px; background: #eceef1; color: #6b7280; }
.cond.sleep { background: #e8ebff; color: #3b46b3; }
.cond.sart { background: #fdf0dd; color: #a3620a; }
footer { margin-top: 3rem; color: #9aa3ad; font-size: .8rem; }
@media (prefers-color-scheme: dark) {
  body { background: #14161a; color: #e6e8eb; }
  .chip, .card { background: #1c1f24; border-color: #2c3138; color: #e6e8eb; }
  .chip:hover, .card:hover { border-color: #495059; box-shadow: none; }
  .cond { background: #262a30; color: #9aa3ad; }
  .cond.sleep { background: #262c55; color: #aeb7ff; }
  .cond.sart { background: #3d2f18; color: #e8b96a; }
}
"""

    # the page is only written when a report changes, so a fixed '2 hours ago'
    # would be wrong by tomorrow. The date is in the page, the browser turns
    # it into 'x hours ago' every time somebody opens it
    script = """
const rtf = new Intl.RelativeTimeFormat(undefined, {numeric: 'always'});
const units = [['year', 31536000], ['month', 2592000], ['week', 604800],
               ['day', 86400], ['hour', 3600], ['minute', 60]];
document.querySelectorAll('time[data-ts]').forEach(el => {
  const seconds = Date.now() / 1000 - Number(el.dataset.ts);
  const unit = units.find(u => Math.abs(seconds) >= u[1]);
  el.textContent = unit ? rtf.format(-Math.round(seconds / unit[1]), unit[0])
                        : 'just now';
});
"""

    chips = '\n'.join([f'<span class="chip">{lab} <b>{count}</b></span>'
                       for lab, count in labs.items()])

    cards = '\n'.join(
        [f'<a class="card" href="reports/{name}" title="{name}">'
         f'<span class="who"><span class="lab">{lab_id}</span>'
         f'<span class="subj">{subj_id}</span></span>'
         f'<span class="meta"><span class="cond {condition.lower()}">{condition}</span>'
         f'<time data-ts="{mtime:.0f}" title="{time.strftime("%Y-%m-%d %H:%M", time.localtime(mtime))}">'
         f'{time.strftime("%Y-%m-%d", time.localtime(mtime))}</time></span></a>'
         for mtime, lab_id, subj_id, condition, name in entries])
    body = (f'<div class="grid">\n{cards}\n</div>' if reports else
            f'<p>No reports yet in {reports_dir.name}/</p>')

    page = (f'<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
            f'<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<title>ManyBeds data reports</title>\n{marker}\n'
            f'<style>{css}</style>\n</head>\n<body>\n'
            f'<header>\n<h1>ManyBeds data reports</h1>\n'
            f'<p>{len(reports)} report(s) of {len(labs)} lab(s), newest first</p>\n'
            f'<div class="chips">\n{chips}\n</div>\n</header>\n'
            f'<main>\n{body}\n</main>\n'
            f'<footer>last change {time.strftime("%Y-%m-%d %H:%M")}</footer>\n'
            f'<script>{script}</script>\n</body>\n</html>\n')

    html_file.write_text(page, encoding='utf-8')
    return html_file


class XLSXOverview(object):
    """overview.xlsx tracking every recording and its processing state.

    The file is meant to be edited by humans and machine alike, so all writes
    happen at the cell level via openpyxl: existing rows, human formatting,
    manually inserted columns and extra sheets are all preserved. Each lab
    (C??) has its own sheet, kept alphabetically sorted, preceded by a
    machine-owned summary sheet.
    """

    # default columns for a fresh sheet; more may be added/inserted over time
    columns = ['participant_id', 'sex', 'condition', 'timestamp', 'location',
               'behavioural_checked', 'preprocessed']

    # subjects with this exp_status are considered done with the auditory test
    completed_status = 'completed auditory recognition'

    # machine-owned overview sheet, always kept first
    summary_sheet = 'summary'

    def __init__(self, nextcloud_dir=config.nextcloud_dir):
        self.xlsx_file = Path(nextcloud_dir) / 'overview.xlsx'

    def _load_wb(self):
        """open the workbook, creating an empty one if it does not exist yet"""
        if self.xlsx_file.exists():
            return openpyxl.load_workbook(self.xlsx_file)
        wb = openpyxl.Workbook()
        wb.remove(wb.active)  # drop the default empty sheet
        return wb

    def _get_ws(self, wb, lab_id):
        """return the sheet for lab_id, creating it (with header) if missing"""
        if lab_id in wb.sheetnames:
            return wb[lab_id]
        ws = wb.create_sheet(lab_id)
        ws.append(self.columns)  # header row
        return ws

    def _header(self, ws):
        """{column name -> 1-based column index} from the sheet's header row"""
        return {c.value: c.column for c in ws[1] if c.value is not None}

    def _ensure_col(self, ws, header, name):
        """return the column index for `name`, appending it if not present"""
        if name in header:
            return header[name]
        idx = (max(header.values()) + 1) if header else 1
        ws.cell(row=1, column=idx, value=name)
        header[name] = idx
        return idx

    def _find_row(self, ws, header, subj_id):
        """row index of subj_id in the participant_id column, or None"""
        pid_col = header['participant_id']
        for row in range(2, ws.max_row + 1):
            if str(ws.cell(row=row, column=pid_col).value) == str(subj_id):
                return row
        return None

    def _order_sheets(self, wb):
        """summary sheet first, lab sheets alphabetically after it"""
        wb._sheets.sort(key=lambda ws: (ws.title != self.summary_sheet, ws.title))

    def _bold_header(self, ws):
        """make the header row bold, preserving any other font styling"""
        for cell in ws[1]:
            if cell.value is not None and not cell.font.bold:
                f = cell.font
                cell.font = Font(name=f.name, size=f.size, bold=True,
                                 italic=f.italic, color=f.color)

    def _rebuild_summary(self, wb):
        """(re)create the summary sheet: participant count per lab and total"""
        counts = {}
        for ws in wb.worksheets:
            if ws.title == self.summary_sheet:
                continue
            header = self._header(ws)
            if 'participant_id' not in header:
                continue
            pid_col = header['participant_id']
            counts[ws.title] = sum(
                ws.cell(row=r, column=pid_col).value is not None
                for r in range(2, ws.max_row + 1))

        if self.summary_sheet in wb.sheetnames:
            wb.remove(wb[self.summary_sheet])
        ws = wb.create_sheet(self.summary_sheet)
        ws.append(['lab_id', 'n_participants'])
        for lab in sorted(counts):
            ws.append([lab, counts[lab]])
        ws.append(['total', sum(counts.values())])

    def _finalize(self, wb):
        """rebuild the summary, bold every header and order the sheets"""
        self._rebuild_summary(wb)
        for ws in wb.worksheets:
            self._bold_header(ws)
        self._order_sheets(wb)

    def update(self, lab_id, subj_id, column, value):
        "update in sheet lab_id the row of subj_id in column with value"
        wb = self._load_wb()
        ws = self._get_ws(wb, lab_id)
        header = self._header(ws)
        col = self._ensure_col(ws, header, column)
        row = self._find_row(ws, header, subj_id)
        if row is None:  # subject not yet listed -> start a new row
            row = ws.max_row + 1
            ws.cell(row=row, column=header['participant_id'], value=subj_id)
        ws.cell(row=row, column=col, value=value)
        self._finalize(wb)
        wb.save(self.xlsx_file)

    def get(self, lab_id, subj_id=None, column=None, default=None):
        """get a single value, a whole row or a whole column from sheet lab_id.

        - subj_id and column given: the single cell value (default if missing).
        - column=None: dict {column -> value} for that subject's row.
        - subj_id=None: dict {participant_id -> value} for that column.

        The two bulk modes return the raw cell values (None for empty cells);
        `default` is only returned when the sheet/row/column does not exist.
        """
        if subj_id is None and column is None:
            raise ValueError('pass at least one of subj_id or column')

        wb = self._load_wb()
        if lab_id not in wb.sheetnames:
            return default
        ws = wb[lab_id]
        header = self._header(ws)
        if 'participant_id' not in header:
            return default

        # whole column -> {participant_id -> value}
        if subj_id is None:
            if column not in header:
                return default
            pid_col, col = header['participant_id'], header[column]
            out = {}
            for r in range(2, ws.max_row + 1):
                pid = ws.cell(row=r, column=pid_col).value
                if pid is not None:
                    out[pid] = ws.cell(row=r, column=col).value
            return out

        row = self._find_row(ws, header, subj_id)

        # whole row -> {column -> value}
        if column is None:
            if row is None:
                return default
            return {name: ws.cell(row=row, column=idx).value
                    for name, idx in header.items()}

        # single cell
        if column not in header or row is None:
            return default
        val = ws.cell(row=row, column=header[column]).value
        return default if val is None else val

    def scan_new_subj(self):
        """scan the nextcloud C??/C??_export.csv files and add any subject
        that has completed the auditory recognition test to the overview.

        Existing rows are never touched, so human edits are preserved.
        Returns the list of (lab_id, subj_id) that were newly added.
        """
        from data_checks import load_export_csv, infer_lab_id

        wb = self._load_wb()
        added = []
        for csv_file in sorted(Path(config.nextcloud_dir).glob('C*/*_export.csv')):
            lab_id = infer_lab_id(csv_file)
            df = load_export_csv(lab_id)
            completed = df[df['exp_status'].astype(str).str.contains(
                self.completed_status, case=False, na=False)]

            ws = self._get_ws(wb, lab_id)
            header = self._header(ws)
            existing = {str(ws.cell(row=r, column=header['participant_id']).value)
                        for r in range(2, ws.max_row + 1)}

            for subj_id, export_row in completed.iterrows():
                if str(subj_id) in existing:
                    continue
                self._append_row(ws, header, subj_id, export_row)
                added.append((lab_id, subj_id))

        if added:
            self._finalize(wb)
            wb.save(self.xlsx_file)
        return added

    def _append_row(self, ws, header, subj_id, export_row):
        """append a new subject row, filling in what the export csv provides"""
        cond = {'wake': 'SART', 'sleep': 'SLEEP'}.get(export_row.get('exp_condition'))
        sex = next((export_row[k] for k in ('sex', 'gender', 'Sex', 'Gender')
                    if k in export_row.index), None)
        values = {'participant_id': subj_id,
                  'sex': sex,
                  'condition': cond,
                  'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                  'location': None,
                  'behavioural_checked': False,
                  'preprocessed': False}
        row = ws.max_row + 1
        for name, value in values.items():
            col = self._ensure_col(ws, header, name)
            ws.cell(row=row, column=col, value=value)
