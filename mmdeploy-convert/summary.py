#!/usr/bin/env python3
"""Generate per-run summary document with sortable tables from model reports.

Usage:
    python3 summary.py [--output-dir <path>] [--summary-only]

Reads all report_quick.json, report_full.json, and reference_onnx/*/report_onnx.json
files from the output directory (companion .html is generated for browser links),
extracts key metrics, and produces:
  - sortable HTML tables (score, FPS)
  - best model recommendations per type (pose/detection)
  - total job run time
  - interactive score-vs-FPS charts (Plotly; use --no-chart to omit)
"""
import sys, os, json, re, time, argparse, glob, math
from datetime import timedelta

from report_html import html_path_for, sync_all_report_html, write_model_report
from report_table import (
    REF_ONNX_DET_COLS,
    REF_ONNX_POSE_COLS,
    results_columns_for_compare,
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
MODELS_PATH = os.path.join(PROJECT_DIR, 'models.json')

# TRT output base (models.json "out") → reference_onnx folder name
_REF_DIR_BY_MODEL_NAME = {
    'rtmdet_nano': 'rtmdet_nano_320-8xb32_coco-person',
    'rtmdet_m': 'rtmdet_m_640-8xb32_coco-person',
    'rtmw-m': 'rtmw-m_256x192',
    'rtmw-l-256': 'rtmw-l_256x192',
    'rtmw-l': 'rtmw-l_384x288',
}


def _load_out_to_ref_dir():
    """Map TRT output slug (e.g. rtmw-m_256x192) to reference_onnx dir name."""
    out_to_ref = {}
    if not os.path.exists(MODELS_PATH):
        return out_to_ref
    with open(MODELS_PATH, encoding='utf-8') as f:
        models = json.load(f)
    by_name = {m['name']: m['out'] for m in models}
    for model_name, ref_dir in _REF_DIR_BY_MODEL_NAME.items():
        out = by_name.get(model_name)
        if out:
            out_to_ref[out] = ref_dir
    return out_to_ref


def _trt_base_out(dir_name):
    """Strip quant/batch suffix: rtmw-m_256x192_fp32_b1 → rtmw-m_256x192."""
    m = re.match(r'^(.+)_(fp32|fp16|int8)_b\d+$', dir_name)
    return m.group(1) if m else dir_name


def _parse_report_file(report_path):
    """Extract summary metrics from a per-model report (JSON preferred, legacy .md fallback)."""
    if not os.path.exists(report_path):
        return {}

    results = {}
    results['_file'] = os.path.basename(report_path)
    results['_path'] = report_path

    if report_path.lower().endswith('.json'):
        from report_table import metrics_from_report_json
        parsed = metrics_from_report_json(report_path)
        if parsed:
            results.update(parsed)
            dir_name = os.path.basename(os.path.dirname(report_path))
            results['dir_name'] = dir_name
            path_norm = report_path.replace('\\', '/')
            results['is_reference'] = '/reference_onnx/' in path_norm
            if results['is_reference']:
                results['ref_out_base'] = os.path.basename(os.path.dirname(report_path))
            return results
        return results

    with open(report_path, encoding='utf-8') as f:
        content = f.read()

    from report_table import parse_results_table_for_summary
    parsed = parse_results_table_for_summary(content)
    if parsed:
        results.update(parsed)
        dir_name = os.path.basename(os.path.dirname(report_path))
        results['dir_name'] = dir_name
        path_norm = report_path.replace('\\', '/')
        results['is_reference'] = '/reference_onnx/' in path_norm
        if results['is_reference']:
            results['ref_out_base'] = os.path.basename(os.path.dirname(report_path))
        return results

    # Legacy report layouts (metrics as rows)
    # Performance: Images/sec for TensorRT
    m = re.search(r'\|\s*Images/sec\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|', content)
    if m:
        results['fps_pth'] = float(m.group(1))
        results['fps_engine'] = float(m.group(2))

    # Detection IoU (quick eval)
    m = re.search(r'\|\s*Mean IoU\s*\|\s*([\d.]+)\s*\|', content)
    if m:
        iou = float(m.group(1))
        results['quick_mean_iou'] = iou
        if 'ap_engine' not in results:
            results['mean_iou'] = iou

    # COCO metrics — PyTorch vs TensorRT compare table (AP/AR columns)
    m = re.search(
        r'\|\s*coco-wholebody\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|'
        r'\s*\|\s*([+-][\d.]+)\s*\|',
        content,
    )
    if m:
        results['ap_pth'] = float(m.group(1))
        results['ar_pth'] = float(m.group(2))
        results['ap_engine'] = float(m.group(3))
        results['ar_engine'] = float(m.group(4))
        results['ap_delta'] = float(m.group(5))
        results['combined_pth'] = (results['ap_pth'] + results['ar_pth']) / 2
        results['combined_engine'] = (results['ap_engine'] + results['ar_engine']) / 2
    else:
        m = re.search(
            r'\|\s*coco-wholebody\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|',
            content,
        )
        if m:
            results['ap_engine'] = float(m.group(1))
            results['ar_engine'] = float(m.group(2))
            results['combined_engine'] = (results['ap_engine'] + results['ar_engine']) / 2

    m = re.search(
        r'\|\s*Combined \(AP\+AR\)/2\s*\|\s*([\d.]+)\s*\|\s*\|\s*([\d.]+)\s*\|\s*\|\s*([+-][\d.]+)\s*\|',
        content,
    )
    if m:
        results['combined_pth'] = float(m.group(1))
        results['combined_engine'] = float(m.group(2))
        results['combined_delta'] = float(m.group(3))

    # Detection: first bbox mAP row in AP|AR table
    if 'ap_engine' not in results:
        m = re.search(r'\|\s*coco/bbox_mAP\s*\|\s*([\d.]+)\s*\|', content)
        if m:
            results['ap_engine'] = float(m.group(1))

    # Verdict
    m = re.search(r'\*\*(PASS|FAIL)\*\*', content)
    if m:
        results['verdict'] = m.group(1)

    # VRAM (compare or single-backend reports)
    m = re.search(r'\|\s*Peak VRAM\s*\|\s*(\d+)\s*MB\s*\|', content)
    if m:
        results['vram'] = f'{m.group(1)} MB'
    else:
        m = re.search(r'\|\s*VRAM\s*\|\s*[^|]*\|\s*(\d+)\s*MB\s*\|', content)
        if m:
            results['vram'] = f'{m.group(1)} MB'

    # Runtime (reference ONNX single-backend)
    m = re.search(r'\|\s*Images/sec\s*\|\s*([\d.]+)\s*\|', content)
    if m and 'fps_engine' not in results:
        results['fps_engine'] = float(m.group(1))

    # Reference ONNX: fallback parse first data row under | Metric | AP | AR |
    if 'ap_engine' not in results and 'COCO Metrics' in content:
        in_coco = False
        for line in content.splitlines():
            if 'COCO Metrics' in line:
                in_coco = True
                continue
            if not in_coco or not line.startswith('|'):
                continue
            if 'Metric' in line or '---' in line or 'Combined' in line:
                continue
            parts = [p.strip() for p in line.split('|')[1:-1]]
            if len(parts) >= 3 and parts[1] != '—':
                try:
                    results['ap_engine'] = float(parts[1])
                    if parts[2] != '—':
                        results['ar_engine'] = float(parts[2])
                        results['combined_engine'] = (results['ap_engine'] + results['ar_engine']) / 2
                    break
                except ValueError:
                    pass

    # Quick eval — pose: mean keypoint pixel offset vs PyTorch
    if 'Per-Keypoint Deviation' in content or 'Per-Keypoint' in content:
        px_means = []
        in_kpt = False
        for line in content.splitlines():
            if 'Per-Keypoint' in line:
                in_kpt = True
                continue
            if in_kpt and line.startswith('##'):
                break
            if in_kpt and re.match(r'^\|\s*\d+\s*\|', line):
                parts = [p.strip() for p in line.split('|')[1:-1]]
                if len(parts) >= 2:
                    try:
                        px_means.append(float(parts[1]))
                    except ValueError:
                        pass
        if px_means:
            results['quick_mean_px'] = sum(px_means) / len(px_means)

    path_norm = report_path.replace('\\', '/')
    results['is_reference'] = '/reference_onnx/' in path_norm
    if results['is_reference']:
        results['ref_out_base'] = os.path.basename(os.path.dirname(report_path))

    dir_name = os.path.basename(os.path.dirname(report_path))
    results['dir_name'] = dir_name

    return results


def _model_type(name):
    return 'pose' if 'rtmw' in name.lower() else 'det'


def _score_for_sorting(r):
    """Sort key for detection tables: mAP (pose uses AP+AR columns, not this)."""
    if 'ap_engine' in r and _model_type(r.get('dir_name', '')) != 'pose':
        return r['ap_engine']
    return 0


def _pose_sort_key(r):
    """Sort pose models by total AP, then total AR."""
    return (r.get('ap_engine', 0), r.get('ar_engine', 0))


def _report_href(report_path, output_dir):
    """Relative path from summary HTML (in output_dir) to a report HTML file."""
    if not report_path:
        return ''
    html_path = html_path_for(report_path)
    if not os.path.exists(html_path):
        return ''
    return os.path.relpath(html_path, output_dir).replace('\\', '/')


def _merge_report_row(dst, src, report_kind):
    """Merge quick/full/ref reports for the same model directory."""
    if report_kind == 'quick':
        if dst.get('_report_kind') != 'full':
            for key in ('fps_pth', 'fps_engine', 'verdict', 'vram'):
                if key in src:
                    dst[key] = src[key]
            dst['_path'] = src.get('_path', dst.get('_path'))
            dst['_report_kind'] = 'quick'
    elif report_kind in ('full', 'ref'):
        for key, val in src.items():
            if key.startswith('_') and key not in ('_path', '_file'):
                continue
            if val is not None and val != '':
                dst[key] = val
        dst['_path'] = src.get('_path', dst.get('_path'))
        dst['_report_kind'] = report_kind


def _collect_reports(output_dir):
    """One row per model directory; full metrics override quick where both exist."""
    by_dir = {}
    json_scans = [
        ('**/report_quick.json', 'quick'),
        ('**/report_full.json', 'full'),
        ('reference_onnx/**/report_onnx.json', 'ref'),
    ]
    md_scans = [
        ('**/report_quick.md', 'quick'),
        ('**/report_full.md', 'full'),
        ('reference_onnx/**/report_onnx.md', 'ref'),
    ]

    def _ingest(path, kind):
        data = _parse_report_file(path)
        if not data:
            return
        data['_path'] = path
        data['display_name'] = data['dir_name']
        key = os.path.normpath(os.path.dirname(path))
        if key not in by_dir:
            by_dir[key] = data
        else:
            _merge_report_row(by_dir[key], data, kind)

    for pattern, kind in json_scans:
        for path in glob.glob(os.path.join(output_dir, pattern)):
            _ingest(path, kind)

    for pattern, kind in md_scans:
        for path in glob.glob(os.path.join(output_dir, pattern)):
            json_path = path[:-3] + '.json' if path.endswith('.md') else path + '.json'
            if os.path.exists(json_path):
                continue
            _ingest(path, kind)

    return list(by_dir.values())


def _build_ref_index(reports):
    """ref_out_base / dir_name → reference row metrics."""
    idx = {}
    for r in reports:
        if r.get('is_reference'):
            key = r.get('ref_out_base') or r.get('dir_name')
            idx[key] = r
    return idx


def _ref_for_trt_row(r, ref_index, out_to_ref):
    if r.get('is_reference'):
        return None
    base = _trt_base_out(r.get('dir_name', ''))
    ref_dir = out_to_ref.get(base)
    if ref_dir:
        return ref_index.get(ref_dir)
    return None


def _fmt_delta(val, ref_val, decimals=4):
    if val is None:
        return '—', ''
    if ref_val is None:
        return f'{val:.{decimals}f}', f'{val:.{decimals}f}'
    d = val - ref_val
    return f'{val:.{decimals}f}', f'{d:+.{decimals}f}'


def _metric_td(abs_val, ref_val, decimals=4):
    abs_s, delta_s = _fmt_delta(abs_val, ref_val, decimals)
    sort = abs_val if abs_val is not None else ''
    return (
        f'<td class="metric-cell" data-sort-value="{sort}" '
        f'data-abs="{abs_s}" data-vs-ref="{delta_s}">{abs_s}</td>'
    )


def _seed_demo_reports(output_dir):
    """Write stub per-model reports and return parsed metric rows for demo summary."""
    pose_rows = [
        ('rtmw-m_256x192_fp32_b1', 'quick', 31.2, 98.5, 0.518, 0.602, 'PASS', 412),
        ('rtmw-m_256x192_fp16_b1', 'quick', 31.0, 142.3, 0.515, 0.598, 'PASS', 268),
        ('rtmw-l_384x288_fp32_b1', 'full', 12.4, 41.2, 0.561, 0.648, 'PASS', 890),
        ('rtmw-x_256x192_int8_b1', 'quick', 29.8, 165.0, 0.492, 0.571, 'FAIL', 198),
    ]
    det_rows = [
        ('rtmdet_nano_320_fp32_b1', 'quick', 48.0, 102.0, None, None, 0.651, 'FAIL', 0),
        ('rtmdet_nano_320_fp16_b1', 'quick', 51.7, 118.4, None, None, 0.649, 'FAIL', 137),
        ('rtmdet_s_640x640_fp32_b1', 'full', 22.1, 76.3, 0.412, None, None, 'PASS', 520),
        ('rtmdet_m_640x640_fp16_b1', 'quick', 18.5, 64.2, 0.445, None, None, 'PASS', 680),
        ('rtmdet_tiny_640x640_int8_b1', 'quick', 35.0, 195.0, 0.358, None, None, 'PASS', 95),
    ]
    ref_pose = ('reference_onnx/rtmw-m_256x192', 'report_onnx.json', 0, 115.4, 0.570, 0.666, 412)
    ref_det = ('reference_onnx/rtmdet_nano_320-8xb32_coco-person', 'report_onnx.json', 0, 135.7, 0.403, None, 198)

    def _write_compare(work, kind, fps_p, fps_e, ap, ar, iou, verdict, vram, is_pose=True, is_full=False):
        path = os.path.join(output_dir, work, f'report_{kind}.json')
        row_pth = {
            'backend': 'PyTorch (fp32)', 'images': 200 if kind == 'quick' else 5000,
            'images_sec': fps_p, 'peak_vram_mb': vram, 'verdict': '—',
        }
        row_eng = {
            'backend': 'TensorRT (fp32)', 'images': 200 if kind == 'quick' else 5000,
            'images_sec': fps_e, 'peak_vram_mb': vram, 'verdict': verdict,
        }
        if is_full and is_pose:
            row_pth.update({'ap': ap - 0.002, 'ar': ar - 0.003, 'combined': (ap + ar) / 2 - 0.0025})
            row_eng.update({'ap': ap, 'ar': ar, 'combined': (ap + ar) / 2})
        elif is_full:
            row_pth['box_ap'] = ap - 0.01 if ap else None
            row_eng['box_ap'] = ap
        elif is_pose:
            row_eng['quick_px'] = 0.45 if verdict == 'PASS' else 2.8
        else:
            row_eng['quick_iou'] = iou
        extra = ['## Verdict', f'**{verdict}** — demo data', '']
        cols = results_columns_for_compare(is_pose=is_pose, mode=kind)
        write_model_report(path, f'Demo {work}', [row_pth, row_eng], cols, extra_sections=extra)

    def _write_ref(rel_dir, fname, fps_e, ap, ar, vram, is_pose=True):
        path = os.path.join(output_dir, rel_dir, fname)
        row = {
            'backend': 'ONNX Reference', 'images': 5000, 'images_sec': fps_e,
            'peak_vram_mb': vram, 'ap': ap, 'verdict': '—',
        }
        cols = REF_ONNX_POSE_COLS if is_pose else REF_ONNX_DET_COLS
        if ar:
            row['ar'] = ar
            row['combined'] = (ap + ar) / 2
        else:
            row['box_ap'] = ap
        write_model_report(path, f'Demo reference', [row], cols)

    for work, kind, fp, fe, ap, ar, ver, vram in pose_rows:
        _write_compare(work, kind, fp, fe, ap, ar, None, ver, vram,
                       is_pose=True, is_full=(kind == 'full'))
    for work, kind, fp, fe, ap, ar, iou, ver, vram in det_rows:
        _write_compare(work, kind, fp, fe, ap, None, iou, ver, vram,
                       is_pose=False, is_full=(kind == 'full'))
    _write_ref(ref_pose[0], ref_pose[1], ref_pose[3], ref_pose[4], ref_pose[5], ref_pose[6], is_pose=True)
    _write_ref(ref_det[0], ref_det[1], ref_det[3], ref_det[4], ref_det[5], ref_det[6], is_pose=False)

    return _collect_reports(output_dir)


def _seed_demo_reports_v2(output_dir):
    """Second synthetic dataset (more models, mixed quick/full) for layout review."""
    pose_rows = [
        ('rtmw-m_256x192_fp32_b1', 'quick', 28.5, 95.2, 0.522, 0.608, 'PASS', 398),
        ('rtmw-m_256x192_fp16_b1', 'quick', 29.1, 138.0, 0.519, 0.604, 'PASS', 255),
        ('rtmw-l_256x192_fp32_b1', 'full', 14.8, 52.1, 0.548, 0.632, 'PASS', 720),
        ('rtmw-l_384x288_fp16_b1', 'full', 11.2, 48.6, 0.555, 0.641, 'PASS', 812),
        ('rtmw-x_256x192_fp32_b1', 'quick', 26.4, 88.0, 0.505, 0.588, 'PASS', 445),
        ('rtmw-x_384x288_int8_b1', 'quick', 9.8, 72.5, 0.488, 0.562, 'FAIL', 156),
    ]
    det_rows = [
        ('rtmdet_nano_320_fp32_b1', 'quick', 52.3, 108.5, None, None, 0.638, 'FAIL', 142),
        ('rtmdet_nano_320_fp16_b1', 'quick', 54.1, 125.0, None, None, 0.641, 'PASS', 128),
        ('rtmdet_s_640x640_fp32_b1', 'full', 24.0, 82.4, 0.428, None, None, 'PASS', 498),
        ('rtmdet_m_640x640_fp32_b1', 'full', 16.2, 58.7, 0.451, None, None, 'PASS', 645),
        ('rtmdet_l_640x640_fp16_b1', 'quick', 8.5, 32.1, 0.468, None, None, 'PASS', 1120),
        ('rtmdet_tiny_640x640_int8_b1', 'quick', 38.2, 210.0, 0.362, None, None, 'PASS', 88),
    ]
    ref_pose = ('reference_onnx/rtmw-m_256x192', 'report_onnx.json', 0, 118.2, 0.572, 0.668, 405)
    ref_det = ('reference_onnx/rtmdet_nano_320-8xb32_coco-person', 'report_onnx.json', 0, 140.1, 0.407, None, 205)

    def _write_compare(work, kind, fps_p, fps_e, ap, ar, iou, verdict, vram, is_pose=True, is_full=False):
        path = os.path.join(output_dir, work, f'report_{kind}.json')
        row_pth = {
            'backend': 'PyTorch (fp32)', 'images': 200 if kind == 'quick' else 5000,
            'images_sec': fps_p, 'peak_vram_mb': vram, 'verdict': '—',
        }
        row_eng = {
            'backend': 'TensorRT (fp16)', 'images': 200 if kind == 'quick' else 5000,
            'images_sec': fps_e, 'peak_vram_mb': vram, 'verdict': verdict,
        }
        if is_full and is_pose:
            row_pth.update({'ap': ap - 0.003, 'ar': ar - 0.004, 'combined': (ap + ar) / 2 - 0.0035})
            row_eng.update({'ap': ap, 'ar': ar, 'combined': (ap + ar) / 2})
        elif is_full:
            row_pth['box_ap'] = ap - 0.012 if ap else None
            row_eng['box_ap'] = ap
        elif is_pose:
            row_eng['quick_px'] = 0.38 if verdict == 'PASS' else 3.1
        else:
            row_eng['quick_iou'] = iou
        extra = [
            '## Build Stages',
            '',
            '| Stage | Duration (s) |',
            '|-------|-------------:|',
            '| pth → ONNX | 42 |',
            '| ONNX → TRT | 76 |',
            '| **Total time to produce** | **128.5** |',
            '',
            '## Verdict',
            f'**{verdict}** — demo review set v2',
            '',
        ]
        cols = results_columns_for_compare(is_pose=is_pose, mode=kind)
        write_model_report(path, f'Demo {work}', [row_pth, row_eng], cols, extra_sections=extra)

    def _write_ref(rel_dir, fname, fps_e, ap, ar, vram, is_pose=True):
        path = os.path.join(output_dir, rel_dir, fname)
        row = {
            'backend': 'ONNX Reference', 'images': 5000, 'images_sec': fps_e,
            'peak_vram_mb': vram, 'ap': ap, 'verdict': '—',
        }
        cols = REF_ONNX_POSE_COLS if is_pose else REF_ONNX_DET_COLS
        if ar:
            row['ar'] = ar
            row['combined'] = (ap + ar) / 2
        else:
            row['box_ap'] = ap
        write_model_report(path, 'Demo reference', [row], cols)

    for work, kind, fp, fe, ap, ar, ver, vram in pose_rows:
        _write_compare(work, kind, fp, fe, ap, ar, None, ver, vram,
                       is_pose=True, is_full=(kind == 'full'))
    for work, kind, fp, fe, ap, ar, iou, ver, vram in det_rows:
        _write_compare(work, kind, fp, fe, ap, None, iou, ver, vram,
                       is_pose=False, is_full=(kind == 'full'))
    _write_ref(ref_pose[0], ref_pose[1], ref_pose[3], ref_pose[4], ref_pose[5], ref_pose[6], is_pose=True)
    _write_ref(ref_det[0], ref_det[1], ref_det[3], ref_det[4], ref_det[5], ref_det[6], is_pose=False)

    return _collect_reports(output_dir)


def build_summary(output_dir, include_chart=True, reports=None, demo_banner=False):
    if reports is None:
        reports = _collect_reports(output_dir)

    if not reports:
        print('No reports found. Run eval.ps1 or run.py eval first.')
        return

    timestamp = time.strftime('%Y%m%d_%H%M%S')
    summary_path = os.path.join(output_dir, f'summary_{timestamp}.html')
    sync_all_report_html(output_dir, summary_path)

    # Separate by type
    pose = [r for r in reports if _model_type(r['dir_name']) == 'pose']
    det = [r for r in reports if _model_type(r['dir_name']) == 'det']
    out_to_ref = _load_out_to_ref_dir()
    ref_index = _build_ref_index(reports)

    # Build HTML
    html = []
    html.append('<!DOCTYPE html>')
    html.append('<html><head><meta charset="utf-8">')
    html.append('<title>Model Export Results</title>')
    html.append('<style>')
    html.append('body { font-family: -apple-system, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }')
    html.append('table { border-collapse: collapse; width: 100%; margin: 10px 0; }')
    html.append('th, td { border: 1px solid #ddd; padding: 8px; text-align: right; }')
    html.append('th { background: #f5f5f5; cursor: pointer; user-select: none; }')
    html.append('th:hover { background: #eee; }')
    html.append('th[data-sort-dir] { background: #e3e3e3; }')
    html.append('td:first-child, th:first-child { text-align: left; }')
    html.append('.pass { color: green; font-weight: bold; }')
    html.append('.fail { color: red; font-weight: bold; }')
    html.append('.best { background: #e8f5e9; }')
    html.append('.row-fail { background: #ffebee; }')
    html.append('.row-ref { background: #e3f2fd; }')
    html.append('.row-ref td:first-child { box-shadow: inset 4px 0 0 #1565c0; }')
    html.append('.ref-badge { font-size: 11px; font-weight: 600; color: #1565c0; background: #bbdefb; padding: 2px 6px; border-radius: 4px; margin-left: 6px; }')
    html.append('.rec-badge { font-size: 11px; font-weight: 600; color: #2e7d32; background: #c8e6c9; padding: 2px 6px; border-radius: 4px; margin-left: 6px; }')
    html.append('.best td:first-child { box-shadow: inset 4px 0 0 #2e7d32; }')
    html.append('.summary-controls { margin: 16px 0; padding: 12px 16px; background: #fafafa; border: 1px solid #e0e0e0; border-radius: 6px; }')
    html.append('.summary-controls label { font-size: 14px; cursor: pointer; }')
    html.append('h2 { border-bottom: 2px solid #333; padding-bottom: 5px; }')
    html.append('.charts-stack { display: flex; flex-direction: column; gap: 32px; width: 100%; }')
    html.append('.chart-panel { width: 100%; flex: 0 0 auto; display: block; overflow: hidden; }')
    html.append('.chart-plot-wrap { width: 100%; overflow: hidden; }')
    html.append('.plotly-chart { display: block; width: 100% !important; height: 520px !important; min-height: 520px; }')
    html.append('.js-plotly-plot, .plotly-graph-div { width: 100% !important; max-width: 100% !important; }')
    html.append('.modebar { float: none !important; position: absolute !important; right: 8px; top: 8px; }')
    html.append('.chart-hover-popup { display: none; position: fixed; pointer-events: none; background: #1a1a2e; color: #fff; padding: 10px 14px; border-radius: 8px; font-size: 13px; z-index: 1000; box-shadow: 0 4px 14px rgba(0,0,0,.25); max-width: 320px; }')
    html.append('.chart-hover-popup strong { display: block; margin-bottom: 4px; }')
    html.append('</style>')
    html.append('</head><body>')
    run_ts = time.strftime('%Y-%m-%d %H:%M:%S')
    html.append(f'<h1>Model Export Results Summary</h1>')
    html.append(f'<p><em>Run: {run_ts}</em></p>')
    if demo_banner:
        html.append(
            '<p style="background:#fff3cd;border:1px solid #ffc107;border-radius:6px;'
            'padding:12px 16px;color:#664d03;">'
            '<strong>Demo preview</strong> — all metrics and reports below are synthetic '
            'dummy data for layout review only.</p>'
        )

    # Total job run time from JOB_START
    job_end = time.time()
    job_start = globals().get('JOB_START', 0)
    if job_start > 0:
        elapsed = timedelta(seconds=int(job_end - job_start))
        html.append(f'<p>Total job run time: <strong>{elapsed}</strong></p>')

    for category, items in [('Pose Models', pose), ('Detection Models', det)]:
        if not items:
            continue
        table_kind = 'pose' if category == 'Pose Models' else 'det'
        html.append(f'<h2>{category}</h2>')
        html.append('<div class="summary-controls">')
        html.append(
            f'<label><input type="checkbox" class="toggle-vs-ref" data-section="{table_kind}"> '
            'Show scores vs ONNX reference (Δ vs matching reference model)</label>'
        )
        html.append('</div>')
        html.append(f'<div class="summary-table-section" id="summary-section-{table_kind}">')
        _write_table(
            html, items, output_dir,
            highlight_best=True,
            table_kind=table_kind,
            ref_index=ref_index,
            out_to_ref=out_to_ref,
        )
        html.append('</div>')

    # Interactive chart
    if include_chart and (pose or det):
        _build_chart(html, pose, det, output_dir)

    _append_sort_script(html)
    _append_vs_ref_script(html)
    html.append('</body></html>')

    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(html))
    print(f'Summary written to {summary_path}')
    return summary_path


def _write_table(html, items, output_dir, highlight_best=False, table_kind='det',
                 ref_index=None, out_to_ref=None):
    if not items:
        return
    is_pose = table_kind == 'pose'
    ref_index = ref_index or {}
    out_to_ref = out_to_ref or {}

    def _row_rank(r):
        if is_pose:
            ap, ar = _pose_sort_key(r)
            return r.get('fps_engine', 0) + ap * 10 + ar * 10
        score = _score_for_sorting(r)
        return r.get('fps_engine', 0) + score * 10

    best_idx = -1
    if highlight_best and items:
        passing = [r for r in items if r.get('verdict') == 'PASS' and not r.get('is_reference')]
        if passing:
            best_idx = items.index(max(passing, key=_row_rank))

    html.append('<table class="sortable">')
    if is_pose:
        html.append('<tr><th>Model</th><th>FPS (pth)</th><th>FPS (engine)</th>'
                    '<th>AP</th><th>AR</th><th>(AP+AR)/2</th>'
                    '<th>Verdict</th><th>VRAM</th></tr>')
    else:
        html.append('<tr><th>Model</th><th>FPS (pth)</th><th>FPS (engine)</th>'
                    '<th>Box AP</th><th>Verdict</th><th>VRAM</th></tr>')

    for i, r in enumerate(items):
        verdict = r.get('verdict', '—')
        row_classes = []
        if r.get('is_reference'):
            row_classes.append('row-ref')
        if verdict == 'FAIL':
            row_classes.append('row-fail')
        elif highlight_best and i == best_idx and verdict == 'PASS':
            row_classes.append('best')
        row_class = ' '.join(row_classes)

        ref_row = _ref_for_trt_row(r, ref_index, out_to_ref)
        ref_ap = ref_row.get('ap_engine') if ref_row else None
        ref_ar = ref_row.get('ar_engine') if ref_row else None
        ref_comb = ref_row.get('combined_engine') if ref_row else None
        if ref_comb is None and ref_ap is not None and ref_ar is not None:
            ref_comb = (ref_ap + ref_ar) / 2

        fps_p_val = r.get('fps_pth') if 'fps_pth' in r else None
        fps_e_val = r.get('fps_engine') if 'fps_engine' in r else None
        fps_p = f'{fps_p_val:.1f}' if fps_p_val is not None else '—'
        fps_e = f'{fps_e_val:.1f}' if fps_e_val is not None else '—'

        ap_val = r.get('ap_engine') if 'ap_engine' in r else None
        ar_val = r.get('ar_engine') if 'ar_engine' in r else None
        comb_val = r.get('combined_engine')
        if comb_val is None and ap_val is not None and ar_val is not None:
            comb_val = (ap_val + ar_val) / 2

        box_ap = ap_val

        verdict_class = 'pass' if verdict == 'PASS' else ('fail' if verdict == 'FAIL' else '')
        vram = r.get('vram', '—')
        vram_sort = ''
        if isinstance(vram, str):
            m = re.search(r'(\d+)', vram)
            if m:
                vram_sort = m.group(1)

        report_link = _report_href(r.get('_path', ''), output_dir)
        name = r['display_name']
        if report_link:
            model_cell = f'<a href="{report_link}">{name}</a>'
        else:
            model_cell = name
        if r.get('is_reference'):
            model_cell += '<span class="ref-badge">REF ONNX</span>'
        elif highlight_best and i == best_idx and verdict == 'PASS':
            model_cell += '<span class="rec-badge">Recommended</span>'

        def _sort_attr(val):
            if val == '' or val is None:
                return ''
            return f' data-sort-value="{val}"'

        def _plain_td(val, text, decimals=4):
            if val is None:
                return f'<td{_sort_attr("")}>—</td>'
            if isinstance(val, float) and decimals is not None:
                return f'<td{_sort_attr(val)}>{val:.{decimals}f}</td>'
            return f'<td{_sort_attr(val)}>{text}</td>'

        row = [f'<tr class="{row_class}">',
               f'<td{_sort_attr(r["display_name"])}>{model_cell}</td>',
               f'<td{_sort_attr(fps_p_val if fps_p_val is not None else "")}>{fps_p}</td>',
               f'<td{_sort_attr(fps_e_val if fps_e_val is not None else "")}>{fps_e}</td>']
        if is_pose:
            row.append(_metric_td(ap_val, ref_ap))
            row.append(_metric_td(ar_val, ref_ar))
            row.append(_metric_td(comb_val, ref_comb))
        else:
            row.append(_metric_td(box_ap, ref_ap))
        row.append(f'<td{_sort_attr(verdict)} class="{verdict_class}">{verdict}</td>')
        row.append(f'<td{_sort_attr(vram_sort)}>{vram}</td></tr>')
        html.append(''.join(row))
    html.append('</table>')


def _append_sort_script(html):
    """Client-side click-to-sort for all tables with class sortable."""
    html.append('<script>')
    html.append('(function () {')
    html.append('  function cellSortKey(cell) {')
    html.append('    if (!cell) return "";')
    html.append('    var raw = cell.getAttribute("data-sort-value");')
    html.append('    if (raw !== null && raw !== "") {')
    html.append('      var n = parseFloat(raw);')
    html.append('      if (!isNaN(n)) return n;')
    html.append('      return String(raw).toLowerCase();')
    html.append('    }')
    html.append('    return (cell.textContent || "").trim().toLowerCase();')
    html.append('  }')
    html.append('  function setHeaderLabel(th, dir) {')
    html.append('    var label = th.getAttribute("data-sort-label") || th.textContent.replace(/ [\\u25b2\\u25bc]$/, "").trim();')
    html.append('    if (!th.getAttribute("data-sort-label")) th.setAttribute("data-sort-label", label);')
    html.append('    var arrow = dir === "asc" ? "\\u25b2" : dir === "desc" ? "\\u25bc" : "";')
    html.append('    th.textContent = label + (arrow ? " " + arrow : "");')
    html.append('  }')
    html.append('  document.querySelectorAll("table.sortable").forEach(function (table) {')
    html.append('    var headerRow = table.rows[0];')
    html.append('    if (!headerRow) return;')
    html.append('    Array.from(headerRow.cells).forEach(function (th, colIndex) {')
    html.append('      th.setAttribute("title", "Click to sort");')
    html.append('      th.addEventListener("click", function () {')
    html.append('        var prevDir = th.getAttribute("data-sort-dir");')
    html.append('        var dir = prevDir === "asc" ? "desc" : "asc";')
    html.append('        Array.from(headerRow.cells).forEach(function (h) {')
    html.append('          h.removeAttribute("data-sort-dir");')
    html.append('          setHeaderLabel(h, null);')
    html.append('        });')
    html.append('        th.setAttribute("data-sort-dir", dir);')
    html.append('        setHeaderLabel(th, dir);')
    html.append('        var rows = Array.from(table.rows).slice(1);')
    html.append('        rows.sort(function (a, b) {')
    html.append('          var av = cellSortKey(a.cells[colIndex]);')
    html.append('          var bv = cellSortKey(b.cells[colIndex]);')
    html.append('          var cmp = 0;')
    html.append('          if (typeof av === "number" && typeof bv === "number") cmp = av - bv;')
    html.append('          else cmp = String(av).localeCompare(String(bv));')
    html.append('          if (av === "" && bv !== "") return 1;')
    html.append('          if (av !== "" && bv === "") return -1;')
    html.append('          return dir === "asc" ? cmp : -cmp;')
    html.append('        });')
    html.append('        rows.forEach(function (row) { table.appendChild(row); });')
    html.append('      });')
    html.append('    });')
    html.append('  });')
    html.append('})();')
    html.append('</script>')


def _append_vs_ref_script(html):
    """Toggle metric cells between absolute scores and Δ vs ONNX reference (per table)."""
    html.append('<script>')
    html.append('(function () {')
    html.append('  function applyVsRef(section, on) {')
    html.append('    var root = section || document;')
    html.append('    root.querySelectorAll("td.metric-cell").forEach(function (td) {')
    html.append('      var abs = td.getAttribute("data-abs");')
    html.append('      var delta = td.getAttribute("data-vs-ref");')
    html.append('      if (on && delta && delta !== "—") td.textContent = delta;')
    html.append('      else if (abs) td.textContent = abs;')
    html.append('    });')
    html.append('  }')
    html.append('  document.querySelectorAll(".toggle-vs-ref").forEach(function (cb) {')
    html.append('    var sectionId = cb.getAttribute("data-section");')
    html.append('    var section = sectionId ? document.getElementById("summary-section-" + sectionId) : null;')
    html.append('    cb.addEventListener("change", function () { applyVsRef(section, cb.checked); });')
    html.append('  });')
    html.append('})();')
    html.append('</script>')


def _parse_model_quant(r):
    """Split output dir name into base model id and quantization."""
    path = r.get('_path', '').replace('\\', '/')
    d = r.get('dir_name', '')
    if 'reference_onnx' in path:
        return d, 'onnx (ref)'
    m = re.search(r'_(fp32|fp16|int8)(?:_|$)', d)
    if m:
        return d[:m.start()], m.group(1)
    return d, '—'


def _chart_points(items, output_dir, is_pose):
    """Build scatter points for FPS vs score/AP chart."""
    points = []
    for r in items:
        if is_pose:
            y = r.get('ap_engine', 0) or 0
        else:
            y = _score_for_sorting(r)
        x = r.get('fps_engine', 0) or r.get('fps_pth', 0) or 0
        if y <= 0:
            continue
        model, quant = _parse_model_quant(r)
        short = model.replace('rtmdet_', 'det-').replace('rtmw-', 'pose-')
        label_text = f'{short} · {quant}'
        hover_lines = [f'<strong>{model}</strong>', f'Quant: {quant}', f'FPS: {x:.1f}']
        if is_pose:
            if 'ap_engine' in r:
                hover_lines.append(f'AP: {r["ap_engine"]:.4f}')
            if 'ar_engine' in r:
                hover_lines.append(f'AR: {r["ar_engine"]:.4f}')
        elif 'ap_engine' in r:
            hover_lines.append(f'AP: {r["ap_engine"]:.4f}')
        points.append({
            'x': float(x),
            'y': float(y),
            'model': model,
            'quant': quant,
            'label_text': label_text,
            'hover_html': '<br>'.join(hover_lines),
            'path': _report_href(r.get('_path', ''), output_dir),
        })
    return points


def _chart_label_annotations(points):
    """Place labels near markers; push outward with leader lines only when crowded."""
    if not points:
        return [], None, None

    xs = [p['x'] for p in points]
    ys = [p['y'] for p in points]
    pad = 0.15
    x_rng = (max(xs) - min(xs)) or max(abs(v) for v in xs) * 0.25 or 10
    y_rng = (max(ys) - min(ys)) or max(abs(v) for v in ys) * 0.25 or 0.1
    x_lo = min(xs) - x_rng * pad
    x_hi = max(xs) + x_rng * pad
    y_lo = max(0, min(ys) - y_rng * pad)
    y_hi = max(ys) + y_rng * pad
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)

    plot_w, plot_h = 900, 400
    x_span = x_hi - x_lo or 1
    y_span = y_hi - y_lo or 1

    def to_px(x, y):
        return (
            (x - x_lo) / x_span * plot_w,
            (1.0 - (y - y_lo) / y_span) * plot_h,
        )

    def norm_dist(i, j):
        dx = (points[i]['x'] - points[j]['x']) / x_span
        dy = (points[i]['y'] - points[j]['y']) / y_span
        return math.hypot(dx, dy)

    def neighbor_count(i, thresh=0.14):
        return sum(1 for j in range(len(points)) if j != i and norm_dist(i, j) < thresh)

    def label_size(text):
        return max(48, len(text) * 6.0), 20

    def marker_box(i, pad_px=11):
        px, py = to_px(points[i]['x'], points[i]['y'])
        return (px - pad_px, py - pad_px, px + pad_px, py + pad_px)

    def label_box(px, py, ox, oy, text, xanchor):
        w, h = label_size(text)
        if xanchor == 'left':
            left, right = px + ox, px + ox + w
        else:
            left, right = px + ox - w, px + ox
        top, bottom = py + oy - h / 2, py + oy + h / 2
        return (left, top, right, bottom)

    def overlaps(a, b, gap=3):
        return not (a[2] + gap <= b[0] or b[2] + gap <= a[0] or a[3] + gap <= b[1] or b[3] + gap <= a[1])

    def in_plot(box, margin=4):
        return (box[0] >= margin and box[1] >= margin
                and box[2] <= plot_w - margin and box[3] <= plot_h - margin)

    def preferred_angle(i):
        mx, my = points[i]['x'], points[i]['y']
        rx, ry = mx - cx, my - cy
        for j, p in enumerate(points):
            if j == i:
                continue
            d = norm_dist(i, j)
            if d < 0.2:
                rx += (mx - p['x']) / x_span / max(d, 0.02)
                ry += (my - p['y']) / y_span / max(d, 0.02)
        if abs(rx) < 1e-6 and abs(ry) < 1e-6:
            rx, ry = mx - cx, my - cy
        return math.atan2(ry, rx)

    marker_boxes = [marker_box(i) for i in range(len(points))]
    placed_boxes = []
    annotations = []

    order = sorted(range(len(points)), key=lambda i: -neighbor_count(i))

    for i in order:
        p = points[i]
        mx, my = p['x'], p['y']
        mpx, mpy = to_px(mx, my)
        text = p['label_text']
        dense = neighbor_count(i) >= 2
        pref = preferred_angle(i)
        n_angles = 16 if dense else 12
        angles = [
            pref + (2 * math.pi * k / n_angles)
            for k in range(n_angles)
        ]
        angles.sort(key=lambda a: abs(((a - pref + math.pi) % (2 * math.pi)) - math.pi))

        radii = [20, 26, 32, 40, 50, 62, 78, 96] if dense else [14, 18, 22, 28, 34, 42]
        best = None

        for r_px in radii:
            for ang in angles:
                ox = int(round(r_px * math.cos(ang)))
                oy = int(round(r_px * math.sin(ang)))
                xah = 'left' if ox >= 0 else 'right'
                lb = label_box(mpx, mpy, ox, oy, text, xah)
                if not in_plot(lb):
                    continue
                if any(overlaps(lb, marker_boxes[j]) for j in range(len(points))):
                    continue
                if any(overlaps(lb, pb) for pb in placed_boxes):
                    continue
                best = (ox, oy, xah, r_px)
                break
            if best:
                break

        if not best:
            dx, dy = mx - cx, my - cy
            dist = math.hypot(dx, dy) or 1.0
            r_px = 88 if dense else 48
            ox = int(r_px * dx / dist)
            oy = int(r_px * dy / dist)
            xah = 'left' if ox >= 0 else 'right'
            best = (ox, oy, xah, r_px)

        ox, oy, xah, r_px = best
        show_arrow = dense or r_px >= 34
        placed_boxes.append(label_box(mpx, mpy, ox, oy, text, xah))

        annotations.append({
            'x': mx,
            'y': my,
            'xref': 'x',
            'yref': 'y',
            'text': text,
            'showarrow': show_arrow,
            'arrowhead': 2,
            'arrowsize': 0.85 if r_px < 50 else 1,
            'arrowwidth': 1.0,
            'arrowcolor': '#888',
            'ax': 0,
            'ay': 0,
            'xshift': ox,
            'yshift': oy,
            'xanchor': xah,
            'yanchor': 'middle',
            'align': 'left' if xah == 'left' else 'right',
            'font': {'size': 11, 'color': '#222'},
            'bgcolor': 'rgba(255,255,255,0.94)',
            'bordercolor': '#bbb',
            'borderwidth': 1,
            'borderpad': 3,
            'cliponaxis': False,
        })

    return annotations, [x_lo, x_hi], [y_lo, y_hi]


def _build_chart(html, pose_items, det_items, output_dir):
    """Interactive Plotly charts: scroll zoom, pan, hover highlight, labeled markers."""
    html.append('<h2>Score vs FPS Charts</h2>')
    html.append('<p style="color:#555;font-size:14px;">Scroll to zoom, drag to pan. '
                'Hover a marker to highlight it and see model &amp; quant; click to open the report. '
                'Double-click the plot to reset the view.</p>')
    html.append('<div class="charts-stack">')

    chart_configs = []
    for cat_name, items in [('Pose Models', pose_items), ('Detection Models', det_items)]:
        if not items:
            continue
        slug = cat_name.replace(' ', '_')
        is_pose = cat_name == 'Pose Models'
        y_label = 'AP (coco-wholebody)' if is_pose else 'Score'
        points = _chart_points(items, output_dir, is_pose)
        if not points:
            continue

        annotations, x_range, y_range = _chart_label_annotations(points)
        x_lo, x_hi = x_range
        y_lo, y_hi = y_range

        html.append(f'<div class="chart-panel" id="panel_{slug}">')
        html.append(f'<h3>{cat_name}</h3>')
        html.append(f'<div class="chart-plot-wrap"><div id="chart_{slug}" class="plotly-chart"></div></div>')
        html.append('</div>')  # chart-panel

        chart_configs.append({
            'slug': slug,
            'yLabel': y_label,
            'points': points,
            'annotations': annotations,
            'xRange': [x_lo, x_hi],
            'yRange': [y_lo, y_hi],
        })

    html.append('</div>')

    if not chart_configs:
        html.append('<p><em>No chart data (models need FPS and score/AP metrics).</em></p>')
        return

    html.append('<div id="chart-hover-popup" class="chart-hover-popup"></div>')
    html.append('<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>')
    html.append(f'<script id="chart-configs" type="application/json">{json.dumps(chart_configs)}</script>')
    _append_chart_script(html)


def _append_chart_script(html):
    """Shared Plotly init: scroll zoom, pan, hover popup, highlight, click-to-report."""
    html.append('<script>')
    html.append(r'''
(function () {
  var configs = JSON.parse(document.getElementById('chart-configs').textContent);
  var popup = document.getElementById('chart-hover-popup');
  var COLORS = ['#4a90d9','#e67e22','#27ae60','#8e44ad','#c0392b','#16a085','#d35400','#2980b9'];
  var state = {};
  var plotConfig = {
    responsive: true,
    displayModeBar: true,
    scrollZoom: true,
    modeBarButtonsToRemove: ['select2d', 'lasso2d']
  };

  function buildTrace(cfg, highlightIdx) {
    var n = cfg.points.length;
    var sizes = [], colors = [], lineW = [];
    for (var i = 0; i < n; i++) {
      if (highlightIdx === i) {
        sizes.push(20);
        colors.push('#ff5722');
        lineW.push(3);
      } else if (highlightIdx === null) {
        sizes.push(12);
        colors.push(COLORS[i % COLORS.length]);
        lineW.push(1.5);
      } else {
        sizes.push(8);
        colors.push('rgba(74,144,217,0.35)');
        lineW.push(1);
      }
    }
    return {
      x: cfg.points.map(function (p) { return p.x; }),
      y: cfg.points.map(function (p) { return p.y; }),
      mode: 'markers',
      type: 'scatter',
      marker: { size: sizes, color: colors, line: { width: lineW, color: '#333' } },
      hoverinfo: 'none',
      customdata: cfg.points.map(function (p, i) { return i; })
    };
  }

  function setHighlight(cfg, idx) {
    var st = state[cfg.slug];
    var m = buildTrace(cfg, idx).marker;
    Plotly.restyle(st.divId, {
      'marker.size': [m.size],
      'marker.color': [m.color],
      'marker.line.width': [m.line.width]
    }, 0);
  }

  configs.forEach(function (cfg) {
    var divId = 'chart_' + cfg.slug;
    var trace = buildTrace(cfg, null);
    var axisLabelFont = { weight: 'bold' };
    var layout = {
      margin: { t: 48, r: 48, b: 72, l: 72 },
      xaxis: {
        title: { text: 'Images/sec (FPS)', font: axisLabelFont },
        tickfont: axisLabelFont,
        range: cfg.xRange, zeroline: false, automargin: true, nticks: 8, fixedrange: false
      },
      yaxis: {
        title: { text: cfg.yLabel, font: axisLabelFont },
        tickfont: axisLabelFont,
        range: cfg.yRange, zeroline: false, automargin: true, nticks: 8, fixedrange: false
      },
      annotations: cfg.annotations,
      hovermode: 'closest',
      dragmode: 'pan',
      uirevision: cfg.slug
    };
    var chartEl = document.getElementById(divId);
    chartEl.style.width = '100%';
    Plotly.newPlot(divId, [trace], layout, plotConfig);
    requestAnimationFrame(function () { Plotly.Plots.resize(divId); });
    window.addEventListener('resize', function () { Plotly.Plots.resize(divId); });
    state[cfg.slug] = { divId: divId, cfg: cfg, layout: layout };

    var plot = document.getElementById(divId);
    plot.on('plotly_doubleclick', function () {
      Plotly.relayout(divId, {
        'xaxis.range': cfg.xRange,
        'yaxis.range': cfg.yRange
      });
    });
    plot.on('plotly_hover', function (ev) {
      if (!ev.points || !ev.points.length) return;
      var pt = ev.points[0];
      var idx = pt.pointIndex;
      var p = cfg.points[idx];
      setHighlight(cfg, idx);
      popup.innerHTML = p.hover_html + (p.path ? '<br><em>Click to open report</em>' : '');
      popup.style.display = 'block';
      var left = 14, top = 14;
      if (ev.event && ev.event.clientX) {
        left = ev.event.clientX + 14;
        top = ev.event.clientY + 14;
      } else if (pt.bbox) {
        left = pt.bbox.x1 + 12;
        top = pt.bbox.y0 - 8;
      }
      popup.style.left = left + 'px';
      popup.style.top = top + 'px';
    });
    plot.on('plotly_unhover', function () {
      setHighlight(cfg, null);
      popup.style.display = 'none';
    });
    plot.on('plotly_click', function (ev) {
      if (!ev.points || !ev.points.length) return;
      var path = cfg.points[ev.points[0].pointIndex].path;
      if (path) window.open(path, '_blank');
    });
  });
})();
''')
    html.append('</script>')


def build_demo_summary(output_dir=None):
    """Generate an example summary HTML using synthetic model metrics."""
    output_dir = output_dir or os.path.join(OUTPUT_DIR, 'demo_preview')
    os.makedirs(output_dir, exist_ok=True)
    reports = _seed_demo_reports(output_dir)
    return build_summary(output_dir, include_chart=True, reports=reports, demo_banner=True)


def main():
    parser = argparse.ArgumentParser(description='Generate per-run summary from model reports')
    parser.add_argument('--output-dir', default=OUTPUT_DIR, help='Output directory to scan for reports')
    parser.add_argument('--no-chart', action='store_true',
                        help='Omit interactive score-vs-FPS charts from the summary')
    parser.add_argument('--demo', action='store_true',
                        help='Generate example summary from dummy data (writes to output-dir/demo_preview)')
    parser.add_argument('--demo-v2', action='store_true',
                        help='Generate alternate dummy dataset (writes to output-dir/demo_review)')
    args = parser.parse_args()

    if args.demo_v2:
        demo_dir = os.path.join(args.output_dir, 'demo_review')
        reports = _seed_demo_reports_v2(demo_dir)
        path = build_summary(demo_dir, include_chart=not args.no_chart, reports=reports, demo_banner=True)
        print(f'Demo review set: {demo_dir}')
        print(f'Summary: {path}')
    elif args.demo:
        demo_dir = os.path.join(args.output_dir, 'demo_preview')
        reports = _seed_demo_reports(demo_dir)
        build_summary(demo_dir, include_chart=not args.no_chart, reports=reports, demo_banner=True)
    else:
        build_summary(args.output_dir, include_chart=not args.no_chart)


if __name__ == '__main__':
    main()
