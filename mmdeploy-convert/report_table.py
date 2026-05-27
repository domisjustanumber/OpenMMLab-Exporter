"""Per-model results tables: backends as rows, metrics as columns."""

from __future__ import annotations

import html
import json
import os
import re
import time
from typing import Any

from perf_report import _eval_stats

_NUMERIC_COLS = frozenset({
    'images', 'images_sec', 'ms_image', 'peak_vram_mb', 'ap', 'ar', 'combined',
    'box_ap', 'quick_px', 'quick_iou',
})


def _fmt_num(v, decimals=4):
    if v is None or v == '' or v == '—':
        return '—'
    if isinstance(v, (int, float)):
        if decimals == 0:
            return str(int(v))
        return f'{v:.{decimals}f}'
    return str(v)


def _fmt_vram(mb):
    if mb is None or mb == 0 or mb == '—':
        return '—'
    return f'{int(mb)} MB'


def row_from_perf(backend: str, perf: dict | None) -> dict[str, Any]:
    """Build a results-table row from a perf JSON eval block."""
    row = {'backend': backend}
    if not perf or 'eval' not in perf:
        return row
    ev = perf['eval']
    n, total, ips, ms, ms_data, vram = _eval_stats(ev)
    row['images'] = n if n != '—' else None
    row['images_sec'] = ips if ips else None
    row['ms_image'] = ms
    if row['ms_image'] is None and row['images_sec']:
        row['ms_image'] = round(1000 / float(row['images_sec']), 2)
    elif row['ms_image'] is None and total and isinstance(row['images'], int) and row['images'] > 0:
        row['ms_image'] = round(1000 * float(total) / row['images'], 2)
    row['peak_vram_mb'] = vram if vram else None
    return row


def enrich_timing_fields(row: dict) -> dict:
    """Fill ms/image from FPS when a row was built without perf JSON."""
    if row.get('ms_image') is None and row.get('images_sec'):
        row['ms_image'] = round(1000 / float(row['images_sec']), 2)
    return row


def add_coco_primary(row: dict, metrics: dict | None, label='coco-wholebody'):
    if not metrics:
        return
    from coco_metrics_table import pair_ap_ar_metrics
    by_label = {lb: (ap, ar) for lb, ap, ar in pair_ap_ar_metrics(metrics)}
    if label in by_label:
        ap, ar = by_label[label]
        row['ap'] = ap
        row['ar'] = ar
        if ap is not None and ar is not None:
            row['combined'] = (ap + ar) / 2
    elif 'coco/bbox_mAP' in by_label or any('bbox' in k for k in by_label):
        for lb, (ap, ar) in by_label.items():
            if 'bbox' in lb or 'mAP' in lb:
                row['box_ap'] = ap
                break
    for lb, (ap, ar) in by_label.items():
        if 'bbox' in lb and ap is not None:
            row['box_ap'] = ap
            break


# (key, header, decimals for display/sort)
RESULTS_TIMING_COLS = [
    ('backend', 'Backend', None),
    ('images', 'Images', 0),
    ('images_sec', 'FPS', 1),
    ('ms_image', 'ms/image', 2),
    ('peak_vram_mb', 'Peak VRAM', 0),
]

RESULTS_POSE_QUICK_COLS = RESULTS_TIMING_COLS + [
    ('quick_px', 'px offset vs pth', 2),
    ('verdict', 'Verdict', None),
]

RESULTS_POSE_FULL_COLS = RESULTS_TIMING_COLS + [
    ('ap', 'AP', 4),
    ('ar', 'AR', 4),
    ('combined', '(AP+AR)/2', 4),
    ('verdict', 'Verdict', None),
]

RESULTS_DET_QUICK_COLS = RESULTS_TIMING_COLS + [
    ('quick_iou', 'Quick IoU', 4),
    ('verdict', 'Verdict', None),
]

RESULTS_DET_FULL_COLS = RESULTS_TIMING_COLS + [
    ('box_ap', 'Box AP', 4),
    ('verdict', 'Verdict', None),
]

REF_ONNX_POSE_COLS = RESULTS_TIMING_COLS + [
    ('ap', 'AP', 4),
    ('ar', 'AR', 4),
    ('combined', '(AP+AR)/2', 4),
    ('verdict', 'Verdict', None),
]

REF_ONNX_DET_COLS = RESULTS_TIMING_COLS + [
    ('box_ap', 'Box AP', 4),
    ('verdict', 'Verdict', None),
]

# Back-compat aliases
COMPARE_QUICK_POSE_COLS = RESULTS_POSE_QUICK_COLS
COMPARE_QUICK_DET_COLS = RESULTS_DET_QUICK_COLS
COMPARE_FULL_POSE_COLS = RESULTS_POSE_FULL_COLS
COMPARE_FULL_DET_COLS = RESULTS_DET_FULL_COLS
REF_ONNX_COLS = REF_ONNX_POSE_COLS  # prefer results_columns_for_reference()


def is_pose_model(name: str) -> bool:
    return 'rtmw' in (name or '').lower()


def results_columns_for_compare(is_pose: bool, mode: str) -> list[tuple]:
    """Per-model TRT compare table columns by model type and eval mode."""
    if is_pose:
        return RESULTS_POSE_QUICK_COLS if mode == 'quick' else RESULTS_POSE_FULL_COLS
    return RESULTS_DET_QUICK_COLS if mode == 'quick' else RESULTS_DET_FULL_COLS


def results_columns_for_reference(model_name: str, row: dict | None = None) -> list[tuple]:
    """Reference ONNX report columns (pose vs detection)."""
    if is_pose_model(model_name):
        return REF_ONNX_POSE_COLS
    if row and row.get('ar') is not None:
        return REF_ONNX_POSE_COLS
    if row and row.get('box_ap') is not None and row.get('ar') is None:
        return REF_ONNX_DET_COLS
    return REF_ONNX_DET_COLS


def _cell_display(key: str, row: dict, decimals):
    val = row.get(key)
    if key == 'backend':
        return str(val or '—')
    if key == 'peak_vram_mb':
        return _fmt_vram(val)
    if key == 'verdict':
        return str(val or '—')
    if decimals is not None:
        return _fmt_num(val, decimals)
    return str(val if val is not None else '—')


def _cell_sort_value(key: str, row: dict):
    val = row.get(key)
    if val is None or val == '' or val == '—':
        return ''
    if key == 'peak_vram_mb':
        return int(val) if val else ''
    if key == 'verdict':
        return str(val)
    if isinstance(val, (int, float)):
        return val
    return str(val).lower()


def format_results_markdown(rows: list[dict], columns: list[tuple]) -> list[str]:
    """Markdown table lines (backends × metrics)."""
    headers = [h for _, h, _ in columns]
    lines = [
        '| ' + ' | '.join(headers) + ' |',
        '|' + '|'.join('---:' if k in _NUMERIC_COLS else '---' for k, _, _ in columns) + '|',
    ]
    for row in rows:
        cells = [_cell_display(k, row, d) for k, _, d in columns]
        lines.append('| ' + ' | '.join(cells) + ' |')
    return lines


def format_results_html_table(rows: list[dict], columns: list[tuple]) -> str:
    """HTML sortable table."""
    out = ['<table class="sortable">', '<tr>']
    for key, header, _ in columns:
        cls = ' class="num"' if key in _NUMERIC_COLS else ''
        out.append(f'<th{cls}>{html.escape(header)}</th>')
    out.append('</tr>')
    for row in rows:
        out.append('<tr>')
        for key, _, decimals in columns:
            text = _cell_display(key, row, decimals)
            sort_val = _cell_sort_value(key, row)
            sort_attr = f' data-sort-value="{html.escape(str(sort_val))}"' if sort_val != '' else ''
            cls = ' class="num"' if key in _NUMERIC_COLS else ''
            if key == 'verdict':
                vcls = 'pass' if text == 'PASS' else ('fail' if text == 'FAIL' else '')
                if vcls:
                    out.append(f'<td{sort_attr} class="{vcls}">{html.escape(text)}</td>')
                else:
                    out.append(f'<td{sort_attr}>{html.escape(text)}</td>')
            else:
                out.append(f'<td{sort_attr}{cls}>{html.escape(text)}</td>')
        out.append('</tr>')
    out.append('</table>')
    return '\n'.join(out)


def parse_results_table_for_summary(content: str) -> dict:
    """Extract summary metrics from ## Results backend-rows table."""
    results = {}
    lines = content.splitlines()
    start = None
    for i, line in enumerate(lines):
        if line.strip() == '## Results':
            start = i + 1
            break
    if start is None:
        return results

    table_lines = []
    for line in lines[start:]:
        if line.strip().startswith('|'):
            table_lines.append(line)
        elif table_lines:
            break

    if len(table_lines) < 2:
        return results

    headers = [h.strip().lower() for h in table_lines[0].split('|')[1:-1]]
    col_idx = {h: i for i, h in enumerate(headers)}

    def _get(cells, name):
        aliases = {
            'fps': ['fps', 'images/sec', 'images / sec'],
            'ms/image': ['ms/image', 'ms/image (inference)'],
            'peak vram': ['peak vram'],
            'ap': ['ap'],
            'ar': ['ar'],
            'px offset vs pth': ['px offset vs pth', 'quick px (vs pth)', 'quick px ↓pth'],
            'quick iou': ['quick iou'],
            'box ap': ['box ap'],
            '(ap+ar)/2': ['(ap+ar)/2'],
        }
        for alias in aliases.get(name, [name]):
            if alias in col_idx:
                v = cells[col_idx[alias]].strip()
                return v if v and v != '—' else None
        return None

    rows_by_backend = {}
    for line in table_lines[2:]:
        cells = [c.strip() for c in line.split('|')[1:-1]]
        if not cells:
            continue
        backend = cells[col_idx.get('backend', 0)].lower()
        rows_by_backend[backend] = cells

    def _float_cell(cells, name):
        v = _get(cells, name)
        if v is None:
            return None
        try:
            return float(v.replace(' MB', '').strip())
        except ValueError:
            return None

    pth = None
    eng = None
    ref = None
    for bk, cells in rows_by_backend.items():
        if 'pytorch' in bk:
            pth = cells
        elif 'tensorrt' in bk:
            eng = cells
        elif 'onnx' in bk or 'reference' in bk:
            ref = cells

    target = eng or ref
    if pth:
        v = _float_cell(pth, 'fps')
        if v is not None:
            results['fps_pth'] = v
        vram = _get(pth, 'peak vram')
        if vram:
            results['vram_pth'] = vram

    if target:
        v = _float_cell(target, 'fps')
        if v is not None:
            results['fps_engine'] = v
        for key, res_key in (('ap', 'ap_engine'), ('ar', 'ar_engine'), ('(ap+ar)/2', 'combined_engine')):
            fv = _float_cell(target, key)
            if fv is not None:
                results[res_key] = fv
        box = _float_cell(target, 'box ap')
        if box is not None:
            results['ap_engine'] = box
        qiou = _float_cell(target, 'quick iou')
        if qiou is not None:
            results['quick_mean_iou'] = qiou
            results['mean_iou'] = qiou
        qpx = _float_cell(target, 'px offset vs pth')
        if qpx is not None:
            results['quick_mean_px'] = qpx
        vram = _get(target, 'peak vram')
        if vram:
            results['vram'] = vram
        ver = _get(target, 'verdict')
        if ver in ('PASS', 'FAIL'):
            results['verdict'] = ver

    return results


def _find_backend_row(rows: list[dict], *substrings: str) -> dict | None:
    for row in rows:
        bk = str(row.get('backend', '')).lower()
        if any(s in bk for s in substrings):
            return row
    return None


def metrics_from_report_rows(rows: list[dict]) -> dict:
    """Summary metrics from Results table rows (dicts keyed by column id)."""
    results = {}
    pth = _find_backend_row(rows, 'pytorch')
    eng = _find_backend_row(rows, 'tensorrt')
    ref = _find_backend_row(rows, 'onnx', 'reference')
    target = eng or ref

    def _vram_str(row):
        if not row:
            return None
        mb = row.get('peak_vram_mb')
        if mb is None or mb == '' or mb == 0:
            return None
        return f'{int(mb)} MB'

    if pth:
        if pth.get('images_sec') is not None:
            results['fps_pth'] = float(pth['images_sec'])
        vram = _vram_str(pth)
        if vram:
            results['vram_pth'] = vram

    if target:
        if target.get('images_sec') is not None:
            results['fps_engine'] = float(target['images_sec'])
        for src, dst in (
            ('ap', 'ap_engine'),
            ('ar', 'ar_engine'),
            ('combined', 'combined_engine'),
        ):
            if target.get(src) is not None:
                results[dst] = float(target[src])
        if target.get('box_ap') is not None:
            results['ap_engine'] = float(target['box_ap'])
        if target.get('quick_iou') is not None:
            results['quick_mean_iou'] = float(target['quick_iou'])
            results['mean_iou'] = results['quick_mean_iou']
        if target.get('quick_px') is not None:
            results['quick_mean_px'] = float(target['quick_px'])
        vram = _vram_str(target)
        if vram:
            results['vram'] = vram
        ver = target.get('verdict')
        if ver in ('PASS', 'FAIL'):
            results['verdict'] = ver

    return results


def build_report_document(
    title: str,
    rows: list[dict],
    columns: list[tuple],
    extra_sections: list[str] | None = None,
) -> dict:
    """Machine-readable per-model report payload."""
    enriched = [enrich_timing_fields(dict(r)) for r in rows]
    return {
        'version': 1,
        'title': title,
        'run_timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'columns': [
            {'key': k, 'header': h, 'decimals': d}
            for k, h, d in columns
        ],
        'rows': enriched,
        'extra_sections_md': '\n'.join(extra_sections).strip() if extra_sections else '',
    }


def write_report_json(json_path: str, document: dict) -> str:
    os.makedirs(os.path.dirname(json_path) or '.', exist_ok=True)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(document, f, indent=2)
        f.write('\n')
    return json_path


def load_report_json(json_path: str) -> dict:
    with open(json_path, encoding='utf-8') as f:
        return json.load(f)


def metrics_from_report_json(json_path: str) -> dict:
    doc = load_report_json(json_path)
    return metrics_from_report_rows(doc.get('rows', []))
