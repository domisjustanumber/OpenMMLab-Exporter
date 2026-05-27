#!/usr/bin/env python3
"""Assemble report_onnx.json + HTML from COCO eval results + ORT EP profile JSON."""

import argparse
import glob
import json
import os
import pickle

from reference_onnx_ep_profile import format_ep_markdown
from report_html import html_path_for, write_model_report
from report_table import add_coco_primary, results_columns_for_reference, row_from_perf
from perf_report import (
    COCO_VAL_IMAGES,
    load_perf_json,
    merge_perf,
    perf_from_metrics,
)

_SKIP_METRIC_KEYS = frozenset({'step', 'epoch'})


def _load_metrics_dict(work_dir):
    """Load COCO metrics from test_results.pkl or latest mmengine work-dir JSON."""
    pkl_path = os.path.join(work_dir, 'test_results.pkl')
    if os.path.exists(pkl_path):
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
        if isinstance(data, dict):
            return data, pkl_path

    candidates = []
    for path in glob.glob(os.path.join(work_dir, '*', '*.json')):
        base = os.path.basename(path)
        if base in ('onnxruntime_ep_profile.json',):
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        candidates.append((mtime, path))

    if not candidates:
        return None, None

    _, latest = max(candidates)
    with open(latest) as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        return None, latest

    metrics = {
        k: v for k, v in raw.items()
        if isinstance(v, (int, float)) and k not in _SKIP_METRIC_KEYS
    }
    return metrics if metrics else None, latest


def has_full_eval_results(work_dir):
    metrics, _ = _load_metrics_dict(work_dir)
    return metrics is not None


def _load_perf(work_dir, metrics):
    perf_path = os.path.join(work_dir, 'perf_reference_onnx.json')
    perf = load_perf_json(perf_path)
    derived = perf_from_metrics(metrics, COCO_VAL_IMAGES, 'reference-onnx', 'onnx')
    perf = merge_perf(perf, derived)

    vram_mb = 0
    if perf and perf.get('eval', {}).get('vram_mb'):
        vram_mb = int(perf['eval']['vram_mb'])

    ep_path = os.path.join(work_dir, 'onnxruntime_ep_profile.json')
    if os.path.exists(ep_path):
        with open(ep_path) as f:
            ep = json.load(f)
        vram_mb = max(vram_mb, int(ep.get('vram_mb_peak', 0) or 0))

    if vram_mb > 0:
        if not perf:
            perf = {'system': {}, 'eval': {}}
        perf.setdefault('eval', {})['vram_mb'] = vram_mb
    return perf


def build_report(work_dir, model_name):
    metrics, metrics_src = _load_metrics_dict(work_dir)
    perf = _load_perf(work_dir, metrics)
    row = row_from_perf('ONNX Reference', perf)
    add_coco_primary(row, metrics)
    row['verdict'] = '—'

    extra = []
    if metrics and metrics_src:
        rel = os.path.relpath(metrics_src, work_dir).replace('\\', '/')
        extra.extend([f'_COCO metrics source: `{rel}`_', ''])
    else:
        extra.append('_Full COCO eval not run yet._')
        extra.append('')

    ep_path = os.path.join(work_dir, 'onnxruntime_ep_profile.json')
    if os.path.exists(ep_path):
        with open(ep_path) as f:
            profile = json.load(f)
        extra.append(format_ep_markdown(profile))
    else:
        extra.extend([
            '## ONNX Runtime — execution provider placement',
            '',
            '_EP profile not available (`onnxruntime_ep_profile.json` missing)._',
            '',
        ])

    title = f'{model_name} [REF ONNX]'
    report_path = os.path.join(work_dir, 'report_onnx.json')
    cols = results_columns_for_reference(model_name, row)
    write_model_report(report_path, title, [row], cols, extra_sections=extra)
    return report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--model-name', default='reference')
    args = parser.parse_args()

    report_path = build_report(args.work_dir, args.model_name)
    print(f'Report written to {report_path} and {html_path_for(report_path)}')


if __name__ == '__main__':
    main()
