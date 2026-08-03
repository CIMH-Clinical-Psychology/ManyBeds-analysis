#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
overview.xlsx: tracks every recording and its processing state.

@author: simon.kern
"""
import time
from pathlib import Path

import openpyxl
from openpyxl.styles import Font

import config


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
