#!/usr/bin/env python3
"""Generate per-run summary document with sortable tables from model reports.

Usage:
    python3 summary.py [--output-dir <path>] [--summary-only]

Reads all report_quick.md, report_full.md, and reference_onnx/*/report_onnx.md
files from the output directory, extracts key metrics, and produces:
  - sortable HTML tables (score, FPS)
  - best model recommendations per type (pose/detection)
  - total job run time
  - interactive score-vs-FPS chart (if --chart is passed)
"""
import sys, os, json, re, time, argparse, glob
from datetime import timedelta

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')


def _parse_md_table(md_path):
    """Extract key-value pairs from markdown tables in a report file."""
    if not os.path.exists(md_path):
        return {}
    with open(md_path) as f:
        content = f.read()

    results = {}
    results['_file'] = os.path.basename(md_path)
    results['_path'] = md_path

    # Performance: Images/sec for TensorRT
    m = re.search(r'\|\s*Images/sec\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|', content)
    if m:
        results['fps_pth'] = float(m.group(1))
        results['fps_engine'] = float(m.group(2))

    # Detection IoU
    m = re.search(r'\|\s*Mean IoU\s*\|\s*([\d.]+)\s*\|', content)
    if m:
        results['mean_iou'] = float(m.group(1))

    # COCO metrics - find the first AP and AR
    for key in ['coco-wholebody/AP', 'bbox/AP']:
        m = re.search(rf'\|\s*{re.escape(key)}\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-][\d.]+)\s*\|', content)
        if m:
            results['ap_pth'] = float(m.group(1))
            results['ap_engine'] = float(m.group(2))
            results['ap_delta'] = float(m.group(3))
            break

    for key in ['coco-wholebody/AR', 'bbox/AR']:
        m = re.search(rf'\|\s*{re.escape(key)}\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-][\d.]+)\s*\|', content)
        if m:
            results['ar_pth'] = float(m.group(1))
            results['ar_engine'] = float(m.group(2))
            results['ar_delta'] = float(m.group(3))
            break

    # Combined (AP+AR)/2
    m = re.search(r'\|\s*Combined \(AP\+AR\)/2\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([+-][\d.]+)\s*\|', content)
    if m:
        results['combined_pth'] = float(m.group(1))
        results['combined_engine'] = float(m.group(2))
        results['combined_delta'] = float(m.group(3))

    # Verdict
    m = re.search(r'\*\*(PASS|FAIL)\*\*', content)
    if m:
        results['verdict'] = m.group(1)

    # VRAM
    m = re.search(r'\|\s*VRAM\s*\|\s*([\d.]+ MB)\s*\|', content)
    if m:
        results['vram'] = m.group(1)

    # From model name in path
    dir_name = os.path.basename(os.path.dirname(md_path))
    results['dir_name'] = dir_name

    return results


def _model_type(name):
    return 'pose' if 'rtmw' in name.lower() else 'det'


def _score_for_sorting(r):
    """Combined score metric: prefer AP, then IoU, then fps ratio."""
    if 'combined_engine' in r:
        return r['combined_engine']
    if 'ap_engine' in r:
        return r['ap_engine']
    if 'mean_iou' in r:
        return r['mean_iou']
    return 0


def build_summary(output_dir, include_chart=False):
    reports = []

    # Collect all report files
    for pattern in ['**/report_quick.md', '**/report_full.md',
                    'reference_onnx/**/report_onnx.md']:
        for path in glob.glob(os.path.join(output_dir, pattern)):
            data = _parse_md_table(path)
            if data:
                data['_path'] = path
                name = data['dir_name']
                if '/reference_onnx/' in path:
                    name = f"{name} (REF ONNX)"
                data['display_name'] = name
                reports.append(data)

    if not reports:
        print('No reports found. Run eval.ps1 or run.py eval first.')
        return

    # Separate by type
    pose = [r for r in reports if _model_type(r['dir_name']) == 'pose']
    det = [r for r in reports if _model_type(r['dir_name']) == 'det']

    # Sort helpers
    def sort_score(r):
        return _score_for_sorting(r)

    def sort_fps(r):
        return r.get('fps_engine', 0)

    # Build HTML
    html = []
    html.append('<!DOCTYPE html>')
    html.append('<html><head><meta charset="utf-8">')
    html.append('<title>Model Export Results</title>')
    html.append('<style>')
    html.append('body { font-family: -apple-system, sans-serif; max-width: 1200px; margin: 0 auto; padding: 20px; }')
    html.append('table { border-collapse: collapse; width: 100%; margin: 10px 0; }')
    html.append('th, td { border: 1px solid #ddd; padding: 8px; text-align: right; }')
    html.append('th { background: #f5f5f5; cursor: pointer; }')
    html.append('th:hover { background: #eee; }')
    html.append('td:first-child, th:first-child { text-align: left; }')
    html.append('.pass { color: green; font-weight: bold; }')
    html.append('.fail { color: red; font-weight: bold; }')
    html.append('.best { background: #e8f5e9; }')
    html.append('h2 { border-bottom: 2px solid #333; padding-bottom: 5px; }')
    html.append('.chart-container { width: 800px; height: 500px; margin: 20px 0; }')
    html.append('.popup { display: none; position: absolute; background: white; border: 1px solid #333; padding: 10px; border-radius: 5px; z-index: 100; }')
    html.append('.summary-box { border: 2px solid #4a90d9; border-radius: 8px; padding: 15px; background: #f0f7ff; margin: 20px 0; }')
    html.append('.summary-box h3 { margin-top: 0; color: #4a90d9; }')
    html.append('</style>')
    html.append('</head><body>')
    html.append('<h1>Model Export Results Summary</h1>')

    # Total job run time from JOB_START
    job_end = time.time()
    job_start = globals().get('JOB_START', 0)
    if job_start > 0:
        elapsed = timedelta(seconds=int(job_end - job_start))
        html.append(f'<p>Total job run time: <strong>{elapsed}</strong></p>')

    # Score-sorted tables
    for category, items in [('Pose Models', pose), ('Detection Models', det)]:
        if not items:
            continue
        html.append(f'<h2>{category} — By Score (descending)</h2>')
        items.sort(key=sort_score, reverse=True)
        _write_table(html, items, highlight_best=True)

        html.append(f'<h2>{category} — By FPS (descending)</h2>')
        items.sort(key=sort_fps, reverse=True)
        _write_table(html, items, highlight_best=True)

    # Best model recommendation
    for category, items in [('Pose', pose), ('Detection', det)]:
        if not items:
            continue
        # Best: highest score+FPS combined
        best = max(items, key=lambda r: sort_score(r) + sort_fps(r) * 0.01)
        html.append(f'<div class="summary-box">')
        html.append(f'<h3>Recommended {category} Model</h3>')
        html.append(f'<p><strong>{best["display_name"]}</strong></p>')
        if 'fps_engine' in best:
            html.append(f'<p>FPS: {best["fps_engine"]:.1f} | ', end='')
        if 'combined_engine' in best:
            html.append(f'Combined (AP+AR)/2: {best["combined_engine"]:.4f} | ', end='')
        if 'ap_engine' in best:
            html.append(f'AP: {best["ap_engine"]:.4f} | ', end='')
        if 'mean_iou' in best:
            html.append(f'Mean IoU: {best["mean_iou"]:.4f} | ', end='')
        html.append(f'Status: <span class="{"pass" if best.get("verdict") == "PASS" else "fail"}">{best.get("verdict", "N/A")}</span></p>')
        html.append(f'</div>')

    # Interactive chart
    if include_chart and (pose or det):
        _build_chart(html, pose, det)

    html.append('</body></html>')

    summary_path = os.path.join(output_dir, 'summary.html')
    with open(summary_path, 'w') as f:
        f.write('\n'.join(html))
    print(f'Summary written to {summary_path}')
    return summary_path


def _write_table(html, items, highlight_best=False):
    if not items:
        return
    best_idx = 0
    if highlight_best and len(items) > 1:
        best_idx = items.index(max(items, key=lambda r: r.get('fps_engine', 0) + _score_for_sorting(r) * 10))

    html.append('<table>')
    html.append('<tr><th>Model</th><th>FPS (pth)</th><th>FPS (engine)</th>'
                '<th>Score</th><th>Verdict</th><th>VRAM</th></tr>')
    for i, r in enumerate(items):
        row_class = 'best' if (highlight_best and i == best_idx) else ''
        fps_p = f'{r.get("fps_pth", 0):.1f}' if 'fps_pth' in r else '—'
        fps_e = f'{r.get("fps_engine", 0):.1f}' if 'fps_engine' in r else '—'
        score = ''
        if 'combined_engine' in r:
            score = f'{r["combined_engine"]:.4f}'
        elif 'ap_engine' in r:
            score = f'AP {r["ap_engine"]:.4f}'
        elif 'mean_iou' in r:
            score = f'IoU {r["mean_iou"]:.4f}'
        verdict = r.get('verdict', '—')
        verdict_class = 'pass' if verdict == 'PASS' else 'fail'
        vram = r.get('vram', '—')

        report_link = r.get('_path', '').replace(PROJECT_DIR, '.').replace('\\', '/')
        if report_link:
            model_cell = f'<a href="{report_link}">{r["display_name"]}</a>'
        else:
            model_cell = r['display_name']

        html.append(f'<tr class="{row_class}">'
                    f'<td>{model_cell}</td>'
                    f'<td>{fps_p}</td><td>{fps_e}</td>'
                    f'<td>{score}</td>'
                    f'<td class="{verdict_class}">{verdict}</td>'
                    f'<td>{vram}</td></tr>')
    html.append('</table>')


def _build_chart(html, pose_items, det_items):
    """Build interactive score vs FPS chart using Chart.js."""
    html.append('<h2>Score vs FPS Chart</h2>')
    html.append('<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>')
    for cat_name, items in [('Pose Models', pose_items), ('Detection Models', det_items)]:
        if not items:
            continue
        chart_id = f'chart_{cat_name.replace(" ", "_")}'
        html.append(f'<div class="chart-container"><canvas id="{chart_id}"></canvas></div>')

        # Build datasets
        points = []
        for r in items:
            score = _score_for_sorting(r)
            fps = r.get('fps_engine', 0) or r.get('fps_pth', 0)
            if score > 0 and fps > 0:
                points.append({
                    'x': fps, 'y': score,
                    'label': r['display_name'],
                    'path': r.get('_path', '').replace(PROJECT_DIR, '.').replace('\\', '/')
                })

        labels = [p['label'] for p in points]
        xs = [p['x'] for p in points]
        ys = [p['y'] for p in points]
        paths = [p['path'] for p in points]

        html.append('<script>')
        html.append(f'new Chart(document.getElementById("{chart_id}"), {{')
        html.append('type: "scatter",')
        html.append('data: {')
        html.append(f'  datasets: [{{')
        html.append(f'    label: "{cat_name}",')
        html.append(f'    data: {json.dumps([{"x": x, "y": y} for x, y in zip(xs, ys)])},')
        html.append('    backgroundColor: "#4a90d9",')
        html.append('    pointRadius: 6,')
        html.append('  }]')
        html.append('},')
        html.append('options: {')
        html.append('  scales: {')
        html.append('    x: { title: { display: true, text: "Images/sec (FPS)" } },')
        html.append('    y: { title: { display: true, text: "Score" } }')
        html.append('  },')
        html.append('  onClick: (e, els) => { if (els.length > 0) {')
        html.append(f'    var paths = {json.dumps(paths)};')
        html.append(f'    var labels = {json.dumps(labels)};')
        html.append('    var idx = els[0].index;')
        html.append('    var link = paths[idx];')
        html.append('    if (link) window.open(link, "_blank");')
        html.append('  }},')
        html.append('  plugins: { tooltip: { callbacks: { label: (ctx) => labels[ctx.dataIndex] } } }')
        html.append('}')
        html.append('});')
        html.append('</script>')


def main():
    parser = argparse.ArgumentParser(description='Generate per-run summary from model reports')
    parser.add_argument('--output-dir', default=OUTPUT_DIR, help='Output directory to scan for reports')
    parser.add_argument('--chart', action='store_true', help='Include interactive score-vs-FPS chart')
    args = parser.parse_args()

    build_summary(args.output_dir, include_chart=args.chart)


if __name__ == '__main__':
    main()
