#!/usr/bin/env python3
"""Profile ONNX Runtime execution-provider placement for a reference ONNX model.

Runs one warmup inference with ORT profiling enabled, parses per-node EP
assignments (from *_kernel_time profile events), and writes:
  - onnxruntime_ep_profile.json
  - markdown section for report_onnx.md

Usage:
  python3 reference_onnx_ep_profile.py --onnx <path> --work-dir <dir> [--model-name NAME]
"""
import argparse
import io
import json
import os
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from perf_report import PeakVramMonitor


def _capture_stderr_session(onnx_path, providers, sess_options):
    """Create InferenceSession while capturing ORT verbose stderr."""
    import onnxruntime as ort

    log_buf = io.StringIO()

    class _StderrCapture:
        def write(self, s):
            log_buf.write(s)

        def flush(self):
            pass

    old_stderr = sys.stderr
    sys.stderr = _StderrCapture()
    try:
        session = ort.InferenceSession(
            onnx_path, sess_options=sess_options, providers=providers)
    finally:
        sys.stderr = old_stderr

    return session, log_buf.getvalue()


def _dummy_inputs(session):
    feeds = {}
    for inp in session.get_inputs():
        shape = []
        for dim in inp.shape:
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            else:
                shape.append(1)
        dtype = np.float32
        if inp.type == 'tensor(int64)':
            dtype = np.int64
        elif inp.type == 'tensor(int32)':
            dtype = np.int32
        elif inp.type == 'tensor(bool)':
            dtype = np.bool_
        feeds[inp.name] = np.ones(shape, dtype=dtype)
    return feeds


def _parse_verbose_log(log_text):
    """Extract nodes mentioned in VerifyEachNodeIsAssignedToAnEp warnings."""
    not_on_preferred = []
    for line in log_text.splitlines():
        if 'VerifyEachNodeIsAssignedToAnEp' not in line:
            continue
        # ORT may log node names on following verbose lines; keep the warning line
        not_on_preferred.append(line.strip())
    return not_on_preferred


def _parse_profile_json(profile_path):
    """Return per-node EP rows from ORT chrome-tracing profile."""
    with open(profile_path) as f:
        events = json.load(f)

    nodes = []
    for ev in events:
        if ev.get('cat') != 'Node':
            continue
        name = ev.get('name', '')
        if not name.endswith('_kernel_time'):
            continue
        args = ev.get('args') or {}
        provider = args.get('provider')
        if not provider:
            continue
        node_name = name[: -len('_kernel_time')]
        nodes.append({
            'node': node_name,
            'op_name': args.get('op_name', ''),
            'node_index': args.get('node_index', ''),
            'provider': provider,
            'dur_us': ev.get('dur', 0),
        })
    return nodes


def profile_onnx_model(onnx_path, work_dir, model_name='reference'):
    import onnxruntime as ort

    os.makedirs(work_dir, exist_ok=True)
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

    sess_options = ort.SessionOptions()
    sess_options.enable_profiling = True
    sess_options.log_severity_level = 0
    sess_options.log_verbosity_level = 1

    session, verbose_log = _capture_stderr_session(onnx_path, providers, sess_options)
    active_providers = session.get_providers()

    vram_monitor = PeakVramMonitor()
    vram_monitor.start()
    feeds = _dummy_inputs(session)
    session.run(None, feeds)
    vram_mb_peak = vram_monitor.stop()
    profile_file = session.end_profiling()
    if profile_file and not os.path.isabs(profile_file):
        profile_file = os.path.join(os.getcwd(), profile_file)

    node_rows = _parse_profile_json(profile_file) if profile_file and os.path.exists(profile_file) else []
    by_provider = Counter(r['provider'] for r in node_rows)
    total = sum(by_provider.values()) or 1

    cpu_nodes = [r for r in node_rows if r['provider'] == 'CPUExecutionProvider']
    # Deduplicate by node name (profile may repeat); keep max duration row
    cpu_by_name = {}
    for r in cpu_nodes:
        prev = cpu_by_name.get(r['node'])
        if not prev or r['dur_us'] > prev['dur_us']:
            cpu_by_name[r['node']] = r
    cpu_nodes = sorted(cpu_by_name.values(), key=lambda x: x['node'])

    op_on_cpu = Counter(r['op_name'] or '?' for r in cpu_nodes)

    result = {
        'model_name': model_name,
        'vram_mb_peak': vram_mb_peak,
        'onnx_path': onnx_path,
        'session_providers_requested': providers,
        'session_providers_active': active_providers,
        'profile_file': os.path.basename(profile_file) if profile_file else None,
        'node_count': len(node_rows),
        'nodes_by_provider': dict(by_provider),
        'nodes_by_provider_pct': {
            k: round(100.0 * v / total, 2) for k, v in by_provider.items()
        },
        'cpu_fallback_nodes': cpu_nodes,
        'cpu_fallback_ops': dict(op_on_cpu),
        'verbose_warnings': _parse_verbose_log(verbose_log),
    }

    out_json = os.path.join(work_dir, 'onnxruntime_ep_profile.json')
    with open(out_json, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(f'Wrote EP profile to {out_json}')

    if profile_file and os.path.exists(profile_file):
        dest = os.path.join(work_dir, os.path.basename(profile_file))
        if os.path.abspath(profile_file) != os.path.abspath(dest):
            try:
                import shutil
                shutil.copy2(profile_file, dest)
            except OSError:
                pass

    return result


def format_ep_markdown(profile):
    """Markdown section for report_onnx.md."""
    lines = [
        '## ONNX Runtime — execution provider placement',
        '',
        'Profile from one warmup inference with ORT profiling enabled '
        '(same provider order as full eval: CUDA → CPU fallback).',
        '',
        f'- **Requested providers:** {", ".join(profile["session_providers_requested"])}',
        f'- **Active providers:** {", ".join(profile["session_providers_active"])}',
        f'- **Nodes profiled (kernel executions):** {profile["node_count"]}',
        '',
        '### Summary by provider',
        '',
        '| Execution provider | Nodes | % |',
        '|--------------------|------:|--:|',
    ]
    for ep, count in sorted(profile['nodes_by_provider'].items(), key=lambda x: -x[1]):
        pct = profile['nodes_by_provider_pct'].get(ep, 0)
        lines.append(f'| {ep} | {count} | {pct:.1f}% |')
    lines.append('')

    cpu_nodes = profile.get('cpu_fallback_nodes') or []
    if cpu_nodes:
        lines.extend([
            '### Nodes on CPU (fallback from GPU)',
            '',
            'These ops were not assigned to `CUDAExecutionProvider` and ran on CPU.',
            '',
            '| Node | Op type | Node index |',
            '|------|---------|------------|',
        ])
        for r in cpu_nodes:
            lines.append(
                f'| {r["node"]} | {r.get("op_name") or "—"} | {r.get("node_index") or "—"} |')
        lines.append('')
        if profile.get('cpu_fallback_ops'):
            lines.append('**CPU fallback op types:** '
                         + ', '.join(f'{k} ({v})' for k, v in sorted(profile['cpu_fallback_ops'].items())))
            lines.append('')
    else:
        lines.extend([
            '### Nodes on CPU (fallback from GPU)',
            '',
            'No nodes ran on `CPUExecutionProvider` during the profiled inference.',
            '',
        ])

    warnings = profile.get('verbose_warnings') or []
    if warnings:
        lines.extend([
            '### ORT verbose warnings (session creation)',
            '',
            '```',
            *warnings[:20],
            '```',
            '',
        ])

    lines.append(
        f'Raw profile data: `onnxruntime_ep_profile.json`'
        + (f', `{profile["profile_file"]}`' if profile.get('profile_file') else '')
        + '.',
    )
    lines.append('')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description='Profile ORT EP placement for reference ONNX')
    parser.add_argument('--onnx', required=True, help='Path to .onnx model')
    parser.add_argument('--work-dir', required=True, help='Reference output directory')
    parser.add_argument('--model-name', default='reference')
    args = parser.parse_args()

    if not os.path.exists(args.onnx):
        print(f'ERROR: ONNX not found: {args.onnx}')
        sys.exit(1)

    profile_onnx_model(args.onnx, args.work_dir, args.model_name)


if __name__ == '__main__':
    main()
