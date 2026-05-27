"""Format runtime / VRAM sections for per-model markdown reports."""

import json
import os
import subprocess
import threading
import time

COCO_VAL_IMAGES = 5000
QUICK_IMAGES = 200


def load_perf_json(path):
    if not path or not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def gpu_memory_used_mb(device_index=0):
    """Current GPU memory used (MB) via nvidia-smi; works for ORT and PyTorch."""
    try:
        r = subprocess.run(
            [
                'nvidia-smi',
                f'--id={device_index}',
                '--query-gpu=memory.used',
                '--format=csv,noheader,nounits',
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if r.returncode == 0 and r.stdout.strip():
            return int(float(r.stdout.strip().splitlines()[0]))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return int(torch.cuda.memory_allocated(device_index) / (1024 * 1024))
    except Exception:
        pass
    return 0


class PeakVramMonitor:
    """Poll GPU memory.used and track peak MB (for ORT / subprocess inference)."""

    def __init__(self, device_index=0, interval_sec=0.2):
        self.device_index = device_index
        self.interval_sec = interval_sec
        self.peak_mb = 0
        self._stop = threading.Event()
        self._thread = None

    def _sample_loop(self):
        while not self._stop.is_set():
            self.peak_mb = max(self.peak_mb, gpu_memory_used_mb(self.device_index))
            self._stop.wait(self.interval_sec)

    def start(self):
        self.peak_mb = gpu_memory_used_mb(self.device_index)
        self._stop.clear()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        self.peak_mb = max(self.peak_mb, gpu_memory_used_mb(self.device_index))
        return self.peak_mb


def perf_from_metrics(metrics, num_images=COCO_VAL_IMAGES, mode='inference', precision='onnx'):
    """Derive timing from mmengine COCO eval `time` / `data_time` (seconds per iter)."""
    if not metrics or not metrics.get('time'):
        return None
    sec_per_iter = float(metrics['time'])
    data_per_iter = float(metrics.get('data_time', 0) or 0)
    total = sec_per_iter * num_images
    return {
        'system': {},
        'eval': {
            'mode': mode,
            'num_images': num_images,
            'total_time_sec': round(total, 2),
            'images_per_sec': round(num_images / total, 2) if total > 0 else 0,
            'ms_per_image': round(sec_per_iter * 1000, 2),
            'ms_data_per_image': round(data_per_iter * 1000, 2),
            'batch_size': 1,
            'precision': precision,
            'timing_source': 'coco_eval_metrics',
        },
    }


def merge_perf(primary, fallback):
    """Fill missing timing fields in primary from fallback perf dict."""
    if not fallback:
        return primary
    if not primary:
        return fallback
    out = {
        'system': primary.get('system') or fallback.get('system') or {},
        'eval': dict(fallback.get('eval', {})),
    }
    out['eval'].update(primary.get('eval', {}))
    pe, fe = primary.get('eval', {}), fallback.get('eval', {})
    if not pe.get('total_time_sec') and fe.get('total_time_sec'):
        out['eval']['total_time_sec'] = fe['total_time_sec']
    if not pe.get('images_per_sec') and fe.get('images_per_sec'):
        out['eval']['images_per_sec'] = fe['images_per_sec']
    if not pe.get('vram_mb') and fe.get('vram_mb'):
        out['eval']['vram_mb'] = fe['vram_mb']
    if not pe.get('ms_per_image') and fe.get('ms_per_image'):
        out['eval']['ms_per_image'] = fe['ms_per_image']
    return out


def _eval_stats(ev):
    n = ev.get('num_images', '—')
    total = ev.get('total_time_sec', 0)
    ips = ev.get('images_per_sec', 0)
    ms = ev.get('ms_per_image')
    if ms is None and ips and ips > 0:
        ms = round(1000 / ips, 2)
    elif ms is None and total and n and isinstance(n, int) and n > 0:
        ms = round(1000 * total / n, 2)
    ms_data = ev.get('ms_data_per_image')
    if ms_data is None and ev.get('data_time'):
        ms_data = round(float(ev['data_time']) * 1000, 2)
    vram = ev.get('vram_mb', 0)
    return n, total, ips, ms, ms_data, vram


def format_perf_single_markdown(perf, backend_label='ONNX Runtime'):
    """Markdown lines for one-backend runtime table."""
    if not perf or 'eval' not in perf:
        return []

    ev = perf['eval']
    n, total, ips, ms, ms_data, vram = _eval_stats(ev)
    prec = ev.get('precision', 'onnx')
    source = ev.get('timing_source', 'wall_clock')
    lines = [
        '## Runtime',
        '',
        f'_Backend: {backend_label} ({prec}) · timing: {source}_',
        '',
        '| Metric | Value |',
        '|--------|------:|',
        f'| Images | {n} |',
    ]
    if total and total > 0:
        lines.append(f'| Total time | {total}s |')
    if ips and ips > 0:
        lines.append(f'| Images/sec | {ips} |')
    if ms is not None:
        lines.append(f'| ms/image (inference) | {ms} |')
    if ms_data is not None:
        lines.append(f'| ms/image (data loading) | {ms_data} |')
    if vram and vram > 0:
        lines.append(f'| Peak VRAM | {vram} MB |')
    else:
        lines.append('| Peak VRAM | — |')
    lines.append('')
    return lines


def format_perf_compare_markdown(perf_pth, perf_eng):
    """Markdown lines for PyTorch vs TensorRT performance table."""
    pp = perf_pth.get('eval', {}) if perf_pth else {}
    pe = perf_eng.get('eval', {}) if perf_eng else {}

    def _fmt_side(ev):
        n = ev.get('num_images', '—')
        total = ev.get('total_time_sec', 0)
        ips = ev.get('images_per_sec', 0)
        ms = ev.get('ms_per_image')
        if ms is None and ips and ips > 0:
            ms = round(1000 / ips, 2)
        elif ms is None and total and isinstance(n, int) and n > 0:
            ms = round(1000 * total / n, 2)
        vram = ev.get('vram_mb', 0)
        prec = ev.get('precision', '—')
        total_s = f'{total}s' if total else '—'
        ips_s = ips if ips else '—'
        ms_s = ms if ms is not None else '—'
        vram_s = f'{vram} MB' if vram else '—'
        return prec, n, total_s, ips_s, ms_s, vram_s

    prec_p, img_p, time_p, ips_p, ms_p, vram_p = _fmt_side(pp)
    prec_e, img_e, time_e, ips_e, ms_e, vram_e = _fmt_side(pe)

    speedup = ''
    p_val = pp.get('images_per_sec', 0) or 0
    e_val = pe.get('images_per_sec', 0) or 0
    if p_val > 0 and e_val > 0:
        speedup = f'{e_val / p_val:.1f}×'

    lines = [
        '## Performance',
        '',
        f'| Metric | PyTorch ({prec_p}) | TensorRT ({prec_e}) | Speedup |',
        '|--------|---------------------|----------------------|---------|',
        f'| Images | {img_p} | {img_e} | — |',
        f'| Total time | {time_p} | {time_e} | {speedup or "—"} |',
        f'| Images/sec | {ips_p} | {ips_e} | {speedup or "—"} |',
        f'| ms/image | {ms_p} | {ms_e} | {speedup or "—"} |',
        f'| Peak VRAM | {vram_p} | {vram_e} | — |',
        '',
    ]
    return lines
