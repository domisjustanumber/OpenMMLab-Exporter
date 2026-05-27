"""Format COCO evaluation metrics with paired AP and AR columns."""

import re

_AP_KEY = re.compile(r'^(.+)/AP(.*)$')
_AR_KEY = re.compile(r'^(.+)/AR(.*)$')


def _row_label(group, suffix):
    suffix = suffix.strip()
    if not suffix:
        return group
    if suffix.startswith('('):
        return f'{group} {suffix}'
    if suffix.startswith('.') and len(suffix) > 1 and suffix[1:].replace('.', '').isdigit():
        return f'{group} @0{suffix}' if len(suffix) <= 3 else f'{group} @{suffix.lstrip(".")}'
    return f'{group} {suffix}'


def pair_ap_ar_metrics(metrics):
    """Group flat COCO metric keys into rows: (label, ap, ar)."""
    ap_vals = {}
    ar_vals = {}
    ap_only = {}

    for key, val in metrics.items():
        if key in ('data_time', 'time'):
            continue
        m = _AP_KEY.match(key)
        if m:
            ap_vals[(m.group(1), m.group(2))] = val
            continue
        m = _AR_KEY.match(key)
        if m:
            ar_vals[(m.group(1), m.group(2))] = val
            continue
        if 'mAP' in key or 'AP' in key:
            ap_only[key] = val

    rows = []
    for group, suffix in sorted(set(ap_vals) | set(ar_vals)):
        rows.append((
            _row_label(group, suffix),
            ap_vals.get((group, suffix)),
            ar_vals.get((group, suffix)),
        ))
    for key in sorted(ap_only):
        rows.append((key, ap_only[key], None))
    return rows


def _fmt(v):
    return f'{v:.4f}' if v is not None else '—'


def format_single_coco_table(metrics):
    """Markdown lines for a single-run COCO table (reference ONNX)."""
    rows = pair_ap_ar_metrics(metrics)
    if not rows:
        return []

    lines = [
        '| Metric | AP | AR |',
        '|--------|---:|---:|',
    ]
    for label, ap, ar in rows:
        lines.append(f'| {label} | {_fmt(ap)} | {_fmt(ar)} |')

    base = next((r for r in rows if r[0] == 'coco-wholebody'), None)
    if base is None:
        base = next((r for r in rows if r[1] is not None and r[2] is not None), None)
    if base and base[2] is not None:
        lines.append(f'| Combined (AP+AR)/2 | {(base[1] + base[2]) / 2:.4f} | |')

    return lines


def format_compare_coco_table(pth_metrics, eng_metrics, ap_delta=0.02):
    """Markdown lines for PyTorch vs TensorRT COCO comparison. Returns (lines, ap_failed)."""
    pth_by_label = {label: (ap, ar) for label, ap, ar in pair_ap_ar_metrics(pth_metrics)}
    eng_by_label = {label: (ap, ar) for label, ap, ar in pair_ap_ar_metrics(eng_metrics)}
    labels = sorted(set(pth_by_label) | set(eng_by_label))

    lines = [
        '| Metric | AP (PyTorch) | AR (PyTorch) | AP (TensorRT) | AR (TensorRT) | Δ AP | Δ AR | Status |',
        '|--------|-------------:|-------------:|--------------:|--------------:|-----:|-----:|--------|',
    ]
    ap_failed = False
    for label in labels:
        ap_p, ar_p = pth_by_label.get(label, (None, None))
        ap_e, ar_e = eng_by_label.get(label, (None, None))
        d_ap = (ap_e - ap_p) if ap_p is not None and ap_e is not None else None
        d_ar = (ar_e - ar_p) if ar_p is not None and ar_e is not None else None
        status = 'OK'
        if d_ap is not None and abs(d_ap) > ap_delta:
            status = 'FAIL'
            ap_failed = True
        d_ap_s = f'{d_ap:+.4f}' if d_ap is not None else '—'
        d_ar_s = f'{d_ar:+.4f}' if d_ar is not None else '—'
        lines.append(
            f'| {label} | {_fmt(ap_p)} | {_fmt(ar_p)} | {_fmt(ap_e)} | {_fmt(ar_e)} | '
            f'{d_ap_s} | {d_ar_s} | {status} |'
        )

    if 'coco-wholebody' in pth_by_label and 'coco-wholebody' in eng_by_label:
        ap_p, ar_p = pth_by_label['coco-wholebody']
        ap_e, ar_e = eng_by_label['coco-wholebody']
        if None not in (ap_p, ar_p, ap_e, ar_e):
            p_c, e_c = (ap_p + ar_p) / 2, (ap_e + ar_e) / 2
            lines.append(
                f'| Combined (AP+AR)/2 | {p_c:.4f} | | {e_c:.4f} | | {e_c - p_c:+.4f} | | |'
            )

    return lines, ap_failed
