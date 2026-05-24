#!/usr/bin/env python3
"""Unified CLI for RTMDet/RTMW TensorRT pipeline. Replaces .ps1 orchestrators."""

import sys, os, json, argparse, subprocess, time, shutil, glob
from datetime import timedelta

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_PATH = os.path.join(PROJECT_DIR, 'models.json')
OUTPUT_DIR = os.path.join(PROJECT_DIR, 'output')
CALIB_CACHE_DIR = os.path.join(PROJECT_DIR, 'calib_cache')
FAILURES = []

# Mapping from model name → (onnx_path, deploy_dir) for reference ONNX evaluation
REFERENCE_ONNX = {
    'rtmdet_m':     ('reference_onnx/rtmdet_m_640x640/rtmdet_m_640-8xb32_coco-person.onnx',
                     'reference_onnx/rtmdet_m_640x640'),
    'rtmdet_nano':  ('reference_onnx/rtmdet_nano_320/rtmdet_nano_320-8xb32_coco-person.onnx',
                     'reference_onnx/rtmdet_nano_320'),
    'rtmw-m':       ('reference_onnx/rtmw-m_256x192/end2end.onnx',
                     'reference_onnx/rtmw-m_256x192'),
    'rtmw-l-256':   ('reference_onnx/rtmw-l_256x192/end2end.onnx',
                     'reference_onnx/rtmw-l_256x192'),
    'rtmw-l':       ('reference_onnx/rtmw-l_384x288/end2end.onnx',
                     'reference_onnx/rtmw-l_384x288'),
}

JOB_START = time.time()


def _bs_slug(bs):
    """Convert batch spec like '1' or '1,4,8' to a directory-safe suffix 'b1' or 'b1-4-8'."""
    return 'b' + bs.replace(',', '-')


def load_models():
    with open(MODELS_PATH) as f:
        return json.load(f)


def _run(cmd, **kwargs):
    result = subprocess.run(cmd, capture_output=False, **kwargs)
    return result


def _record_error(model, quant, step, error, out_name):
    entry = {
        'model': model, 'quant': quant, 'step': step,
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        'error': str(error),
    }
    FAILURES.append(entry)
    err_dir = os.path.join(OUTPUT_DIR, out_name)
    os.makedirs(err_dir, exist_ok=True)
    with open(os.path.join(err_dir, '.error.json'), 'w') as f:
        json.dump(entry, f, indent=2)


def _fail_summary():
    if not FAILURES:
        return
    print('\n' + '=' * 60)
    print('FAILURES')
    print('=' * 60)
    for f in FAILURES:
        print(f'  {f["model"]:15s} [{f["quant"]:5s}]  {f["step"]:20s}  {f["error"]}')
    print('-' * 60)
    print(f'{len(FAILURES)} step(s) FAILED')
    sys.exit(min(len(FAILURES), 255))


def _find_sample_img():
    base = os.path.join(PROJECT_DIR, 'data/coco/val2017')
    candidates = sorted(glob.glob(os.path.join(base, '*.jpg')))
    if candidates:
        return candidates[0]
    print(f'ERROR: no JPEGs found in {base}')
    sys.exit(1)


def cmd_select(args):
    from select_comparison_samples import main as select_main
    if args.force:
        out_dir = os.path.join(PROJECT_DIR, 'data/comparison_samples')
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
            print(f'Removed existing {out_dir}')
    try:
        select_main()
    except Exception as e:
        print(f'ERROR: select failed: {e}')
        sys.exit(1)


def cmd_calib(args):
    models = load_models()
    for m in models:
        if args.model and m['name'] not in args.model:
            continue
        out_name = f"{m['out']}_int8"
        work_dir = os.path.join(OUTPUT_DIR, out_name)

        if args.force:
            cached = os.path.join(CALIB_CACHE_DIR, out_name, 'calib_data.h5')
            if os.path.exists(cached):
                os.remove(cached)
                print(f'  Removed cached calib: {cached}')

        os.makedirs(work_dir, exist_ok=True)

        pth_path = os.path.join(PROJECT_DIR, 'pth', m['pth'])
        if not os.path.exists(pth_path):
            _record_error(m['name'], 'int8', 'calib', f'Checkpoint not found: {pth_path}', out_name)
            if not args.continue_on_error:
                sys.exit(1)
            continue

        shape_cfg = os.path.join(PROJECT_DIR, 'deploy_cfgs', m['shape'])
        model_cfg = os.path.join(PROJECT_DIR, 'model_cfgs', m['model'])
        sample_img = _find_sample_img()

        cmd = [
            sys.executable, os.path.join(PROJECT_DIR, 'generate_calib.py'),
            '--shape-config', shape_cfg,
            '--model-cfg', model_cfg,
            '--checkpoint', pth_path,
            '--sample-img', sample_img,
            '--work-dir', work_dir,
            '--device', 'cuda:0', '--log-level', 'INFO',
            '--batch-size', '1',
            '--cache-name', out_name,
        ]
        if args.use_comparison_samples:
            cmd.append('--use-comparison-samples')

        print(f'\n=== Calib: {m["name"]} ===')
        ret = _run(cmd)
        if ret.returncode != 0:
            _record_error(m['name'], 'int8', 'calib', f'exit code {ret.returncode}', out_name)
            if not args.continue_on_error:
                sys.exit(1)


def cmd_convert(args):
    models = load_models()
    for m in models:
        if args.model and m['name'] not in args.model:
            continue
        for q in args.quant:
            for bs in args.batch_size:
                bs_slug = _bs_slug(bs)
                out_name = f"{m['out']}_{q}_{bs_slug}"
                work_dir = os.path.join(OUTPUT_DIR, out_name)
                if args.force and os.path.exists(work_dir):
                    shutil.rmtree(work_dir)
                    print(f'  Removed existing: {out_name}')
                os.makedirs(work_dir, exist_ok=True)

                pth_path = os.path.join(PROJECT_DIR, 'pth', m['pth'])
                if not os.path.exists(pth_path):
                    _record_error(m['name'], q, 'convert', f'Checkpoint not found: {pth_path}', out_name)
                    if not args.continue_on_error:
                        sys.exit(1)
                    continue

                if q == 'int8':
                    cached_calib = os.path.join(CALIB_CACHE_DIR, f"{m['out']}_int8", 'calib_data.h5')
                    if os.path.exists(cached_calib):
                        shutil.copy2(cached_calib, os.path.join(work_dir, 'calib_data.h5'))
                        print(f'  Using cached calib: {cached_calib}')
                    else:
                        _record_error(m['name'], q, 'convert', f'No cached calib at {cached_calib}', out_name)
                        if not args.continue_on_error:
                            sys.exit(1)
                        continue

                shape_cfg = os.path.join(PROJECT_DIR, 'deploy_cfgs', m['shape'])
                model_cfg = os.path.join(PROJECT_DIR, 'model_cfgs', m['model'])
                sample_img = _find_sample_img()

                cmd = [
                    sys.executable, os.path.join(PROJECT_DIR, 'run_deploy.py'),
                    '--quant', q,
                    '--batch-size', bs,
                    '--shape-config', shape_cfg,
                    '--model-cfg', model_cfg,
                    '--checkpoint', pth_path,
                    '--sample-img', sample_img,
                    '--work-dir', work_dir,
                    '--device', 'cuda:0', '--log-level', 'INFO',
                ]

                print(f'\n=== Convert: {m["name"]} [{q}] [bs={bs}] ===')
                ret = _run(cmd)
                if ret.returncode != 0:
                    _record_error(m['name'], q, 'convert', f'exit code {ret.returncode}', out_name)
                    if not args.continue_on_error:
                        sys.exit(1)
                    continue


def cmd_eval(args):
    models = load_models()
    for m in models:
        if args.model and m['name'] not in args.model:
            continue
        for q in args.quant:
            for bs in args.batch_size:
                bs_slug = _bs_slug(bs)
                out_name = f"{m['out']}_{q}_{bs_slug}"
                work_dir = os.path.join(OUTPUT_DIR, out_name)
                engine_path = os.path.join(work_dir, f"{out_name}.engine")
                model_cfg = os.path.join(PROJECT_DIR, 'model_cfgs', m['model'])
                shape_cfg = os.path.join(PROJECT_DIR, 'deploy_cfgs', m['shape'])
                pth_path = os.path.join(PROJECT_DIR, 'pth', m['pth'])

                if not os.path.exists(engine_path):
                    _record_error(m['name'], q, 'eval', f'Engine not found: {engine_path}', out_name)
                    if not args.continue_on_error:
                        sys.exit(1)
                    continue

                if not args.skip_pth:
                    ret = _run([
                        sys.executable, os.path.join(PROJECT_DIR, 'run_eval.py'),
                        '--mode', 'quick-pth',
                        '--model-cfg', model_cfg,
                        '--checkpoint', pth_path,
                        '--work-dir', work_dir,
                        '--quant', q, '--device', 'cuda:0',
                        '--batch-size', bs,
                        *(['--force'] if args.force else []),
                    ])
                    if ret.returncode != 0:
                        _record_error(m['name'], q, 'eval-quick-pth', f'exit code {ret.returncode}', out_name)
                        if not args.continue_on_error:
                            sys.exit(1)

                ret = _run([
                sys.executable, os.path.join(PROJECT_DIR, 'run_eval.py'),
                '--mode', 'quick-engine',
                '--model-cfg', model_cfg,
                '--engine', engine_path,
                '--work-dir', work_dir,
                '--quant', q, '--device', 'cuda:0',
                *(['--force'] if args.force else []),
            ])
            if ret.returncode != 0:
                _record_error(m['name'], q, 'eval-quick-engine', f'exit code {ret.returncode}', out_name)
                if not args.continue_on_error:
                    sys.exit(1)

            if not args.skip_pth:
                ret = _run([
                    sys.executable, os.path.join(PROJECT_DIR, 'diff_metrics.py'),
                    '--mode', 'quick',
                    '--pth', os.path.join(work_dir, 'quick_pth.json'),
                    '--engine', os.path.join(work_dir, 'quick_engine.json'),
                    '--perf-pth', os.path.join(work_dir, 'perf_quick_pth.json'),
                    '--perf-engine', os.path.join(work_dir, 'perf_quick_engine.json'),
                    '--threshold', str(args.threshold),
                    '--report-dir', work_dir,
                    '--report-name', 'report_quick.md',
                    '--model-name', f'{m["name"]} [{q}]',
                ])
                if ret.returncode != 0:
                    _record_error(m['name'], q, 'eval-quick-compare', f'exit code {ret.returncode}', out_name)
                    if not args.continue_on_error:
                        sys.exit(1)

            if args.full:
                if not args.skip_pth:
                    ret = _run([
                        sys.executable, os.path.join(PROJECT_DIR, 'run_eval.py'),
                        '--mode', 'full-pth',
                        '--model-cfg', model_cfg,
                        '--shape-config', shape_cfg,
                        '--checkpoint', pth_path,
                        '--work-dir', work_dir,
                        '--quant', q, '--device', 'cuda:0',
                        *(['--force'] if args.force else []),
                    ])
                    if ret.returncode != 0:
                        _record_error(m['name'], q, 'eval-full-pth', f'exit code {ret.returncode}', out_name)
                        if not args.continue_on_error:
                            sys.exit(1)

                ret = _run([
                    sys.executable, os.path.join(PROJECT_DIR, 'run_eval.py'),
                    '--mode', 'full-engine',
                    '--model-cfg', model_cfg,
                    '--shape-config', shape_cfg,
                    '--engine', engine_path,
                    '--work-dir', work_dir,
                    '--quant', q, '--device', 'cuda:0',
                    *(['--force'] if args.force else []),
                ])
                if ret.returncode != 0:
                    _record_error(m['name'], q, 'eval-full-engine', f'exit code {ret.returncode}', out_name)
                    if not args.continue_on_error:
                        sys.exit(1)

                if not args.skip_pth:
                    ret = _run([
                        sys.executable, os.path.join(PROJECT_DIR, 'diff_metrics.py'),
                        '--mode', 'full',
                        '--pth', os.path.join(work_dir, 'pth_results.pkl'),
                        '--engine', os.path.join(work_dir, 'engine_results.pkl'),
                        '--perf-pth', os.path.join(work_dir, 'perf_full_pth.json'),
                        '--perf-engine', os.path.join(work_dir, 'perf_full_engine.json'),
                        '--threshold', str(args.threshold),
                        '--ap-delta', str(args.ap_delta),
                        '--report-dir', work_dir,
                        '--report-name', 'report_full.md',
                        '--model-name', f'{m["name"]} [{q}]',
                    ])
                    if ret.returncode != 0:
                        _record_error(m['name'], q, 'eval-full-compare', f'exit code {ret.returncode}', out_name)
                        if not args.continue_on_error:
                            sys.exit(1)

    # Reference ONNX evaluation (optional) — full standalone AP/AR eval
    if args.reference_onnx:
        print('\n=== Reference ONNX Evaluation (full AP/AR) ===')
        ref_models = args.model if args.model else list(REFERENCE_ONNX.keys())
        for name in ref_models:
            if name not in REFERENCE_ONNX:
                continue
            onnx_path, deploy_dir = REFERENCE_ONNX[name]
            onnx_full = os.path.join(PROJECT_DIR, onnx_path)
            if not os.path.exists(onnx_full):
                print(f'  Reference ONNX not found: {onnx_full}')
                continue

            ref_out = os.path.join(OUTPUT_DIR, 'reference_onnx', name)
            os.makedirs(ref_out, exist_ok=True)

            m = next((x for x in load_models() if x['name'] == name), None)
            if not m:
                print(f'  Model not in models.json: {name}')
                continue

            model_cfg = os.path.join(PROJECT_DIR, 'model_cfgs', m['model'])
            shape_cfg = os.path.join(PROJECT_DIR, 'deploy_cfgs', m['shape'])

            print(f'  Reference ONNX full eval: {name}')
            # Build temp deploy config with onnxruntime backend + shape config
            script = (
                f'import mmengine, sys, os\n'
                f'backend = mmengine.Config.fromfile("/root/workspace/mmdeploy/configs/_base_/backends/onnxruntime.py")\n'
                f'shape = mmengine.Config.fromfile("{shape_cfg}")\n'
                f'merged = mmengine.Config(backend.to_dict())\n'
                f'merged.merge_from_dict(shape.to_dict())\n'
                f'temp = os.path.join("{ref_out}", "_onnx_eval_cfg.py")\n'
                f'merged.dump(temp)\n'
                f'print(temp)\n'
            )
            ret = _run([sys.executable, '-c', script])
            if ret.returncode != 0:
                print(f'    Failed to create deploy config')
                continue

            # Run full evaluation via mmdeploy test.py
            test_cfg = os.path.join(ref_out, '_onnx_eval_cfg.py')
            ret = _run([
                sys.executable, '/root/workspace/mmdeploy/tools/test.py',
                test_cfg, model_cfg,
                '--model', onnx_full,
                '--device', 'cuda:0',
                '--out', os.path.join(ref_out, 'onnx_results.pkl'),
            ])
            if ret.returncode != 0:
                print(f'    Full eval failed (exit {ret.returncode})')
                continue

            # Generate standalone report from ONNX results
            script = (
                f'import pickle, os, json\n'
                f'pkl = os.path.join("{ref_out}", "onnx_results.pkl")\n'
                f'if not os.path.exists(pkl):\n'
                f'    print("No results file"); sys.exit(1)\n'
                f'with open(pkl, "rb") as f: data = pickle.load(f)\n'
                f'lines = [f"# {name} [REF ONNX]", ""]\n'
                f'lines.append("## COCO Metrics")\n'
                f'lines.append("| Metric | Value |")\n'
                f'lines.append("|--------|-------|")\n'
                f'if isinstance(data, dict):\n'
                f'    for k, v in sorted(data.items()):\n'
                f'        if isinstance(v, (int, float)) and not k.startswith("_"):\n'
                f'            lines.append(f"| {{k}} | {{v:.4f}} |")\n'
                f'    ap_key = next((k for k in data if "AP" in k and "AR" not in k), None)\n'
                f'    ar_key = next((k for k in data if "AR" in k and "AP" not in k), None)\n'
                f'    if ap_key and ar_key:\n'
                f'        combined = (data[ap_key] + data[ar_key]) / 2\n'
                f'        lines.append(f"| Combined (AP+AR)/2 | {{combined:.4f}} |")\n'
                f'report_path = os.path.join("{ref_out}", "report_onnx.md")\n'
                f'with open(report_path, "w") as f: f.write(chr(10).join(lines) + chr(10))\n'
                f'print(f"Report written to {{report_path}}")\n'
            )
            ret = _run([sys.executable, '-c', script])
            print(f'    Report generated' if ret.returncode == 0 else f'    Report generation failed')


def cmd_all(args):
    calib_args = argparse.Namespace(
        model=args.model, use_comparison_samples=args.use_comparison_samples,
        force=args.force, continue_on_error=args.continue_on_error,
    )
    convert_args = argparse.Namespace(
        model=args.model, quant=args.quant, batch_size=args.batch_size,
        force=args.force, continue_on_error=args.continue_on_error,
    )
    eval_args = argparse.Namespace(
        model=args.model, quant=args.quant, batch_size=args.batch_size,
        full=args.full_eval, skip_pth=False,
        reference_onnx=args.reference_onnx,
        threshold=1.0, ap_delta=0.02,
        force=args.force, continue_on_error=args.continue_on_error,
    )

    if 'int8' in args.quant:
        cmd_calib(calib_args)
    cmd_convert(convert_args)
    if args.full_eval or args.reference_onnx:
        cmd_eval(eval_args)


def cmd_summary(args):
    """Build summary HTML from existing report files."""
    from summary import build_summary
    build_summary(OUTPUT_DIR, include_chart=args.chart)


def main():
    parser = argparse.ArgumentParser(description='RTMDet/RTMW TensorRT pipeline')
    parser.add_argument('--dev-output-dir', default='',
                        help='Host directory to use as output (mounts to /data/output in Docker)')
    sub = parser.add_subparsers(dest='command')

    p = sub.add_parser('select', help='Select 200 comparison samples from COCO val2017')
    p.add_argument('--force', action='store_true')

    p = sub.add_parser('calib', help='Generate INT8 calibration data')
    p.add_argument('--model', nargs='+', help='Model name(s) from models.json')
    p.add_argument('--use-comparison-samples', action='store_true')
    p.add_argument('--force', action='store_true')
    p.add_argument('--continue-on-error', action='store_true')

    p = sub.add_parser('convert', help='Convert pth checkpoints to TensorRT engines')
    p.add_argument('--quant', nargs='+', default=['fp32'], choices=['fp32', 'fp16', 'int8'])
    p.add_argument('--model', nargs='+')
    p.add_argument('--batch-size', nargs='+', default=['1'])
    p.add_argument('--force', action='store_true')
    p.add_argument('--continue-on-error', action='store_true')

    p = sub.add_parser('eval', help='Evaluate engines vs PyTorch checkpoints')
    p.add_argument('--model', nargs='+')
    p.add_argument('--quant', nargs='+', default=['fp32'], choices=['fp32', 'fp16', 'int8'])
    p.add_argument('--batch-size', nargs='+', default=['1'])
    p.add_argument('--full', action='store_true')
    p.add_argument('--skip-pth', action='store_true')
    p.add_argument('--reference-onnx', action='store_true',
                   help='Evaluate reference ONNX models alongside TRT engines')
    p.add_argument('--threshold', type=float, default=1.0)
    p.add_argument('--ap-delta', type=float, default=0.02)
    p.add_argument('--force', action='store_true')
    p.add_argument('--continue-on-error', action='store_true')

    p = sub.add_parser('all', help='End-to-end: calib -> convert [-> eval]')
    p.add_argument('--quant', nargs='+', default=['fp32'], choices=['fp32', 'fp16', 'int8'])
    p.add_argument('--model', nargs='+')
    p.add_argument('--batch-size', nargs='+', default=['1'])
    p.add_argument('--use-comparison-samples', action='store_true')
    p.add_argument('--full-eval', action='store_true')
    p.add_argument('--reference-onnx', action='store_true',
                   help='Evaluate reference ONNX models alongside conversion')
    p.add_argument('--force', action='store_true')
    p.add_argument('--continue-on-error', action='store_true')

    p = sub.add_parser('summary', help='Generate per-run summary HTML from existing reports')
    p.add_argument('--chart', action='store_true', help='Include interactive score-vs-FPS chart')

    args = parser.parse_args()
    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.dev_output_dir:
        global OUTPUT_DIR
        OUTPUT_DIR = args.dev_output_dir
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        print(f'Using output directory: {OUTPUT_DIR}')

    globals()[f'cmd_{args.command}'](args)
    _fail_summary()
    # Auto-generate summary on non-summary commands
    if args.command != 'summary' and args.command != 'select':
        elapsed = timedelta(seconds=int(time.time() - JOB_START))
        print(f'\nTotal job time: {elapsed}')
        print('Generating summary...')
        from summary import build_summary
        build_summary(OUTPUT_DIR)



if __name__ == '__main__':
    main()
