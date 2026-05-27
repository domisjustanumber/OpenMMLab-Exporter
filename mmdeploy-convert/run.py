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
        'out_name': out_name,
        'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime()),
        'error': str(error),
    }
    FAILURES.append(entry)
    print(f'ERROR [{model}] [{quant}] {step}: {error}', flush=True)
    err_dir = os.path.join(OUTPUT_DIR, out_name)
    os.makedirs(err_dir, exist_ok=True)
    with open(os.path.join(err_dir, '.error.json'), 'w') as f:
        json.dump(entry, f, indent=2)
    log_path = os.path.join(OUTPUT_DIR, 'run_errors.jsonl')
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(log_path, 'a', encoding='utf-8') as f:
        f.write(json.dumps(entry) + '\n')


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
    summary = {
        'failed_steps': len(FAILURES),
        'job_elapsed_sec': int(time.time() - JOB_START),
        'failures': FAILURES,
    }
    summary_path = os.path.join(OUTPUT_DIR, 'failures_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)
    print(f'Failure log: {os.path.join(OUTPUT_DIR, "run_errors.jsonl")}')
    print(f'Failure summary: {summary_path}')
    sys.exit(min(len(FAILURES), 255))


def _add_continue_error_args(parser):
    """Default: continue on error and log (unattended-friendly). Use --stop-on-error to abort."""
    parser.set_defaults(continue_on_error=True)
    parser.add_argument(
        '--stop-on-error',
        dest='continue_on_error',
        action='store_false',
        help='Stop at first failure (default: continue and log all errors)',
    )


def _find_sample_img():
    base = os.path.join(PROJECT_DIR, 'data/coco/val2017')
    candidates = sorted(glob.glob(os.path.join(base, '*.jpg')))
    if candidates:
        return candidates[0]
    print(f'ERROR: no JPEGs found in {base}')
    sys.exit(1)


PIPELINE_STATE_DIR = os.path.join(OUTPUT_DIR, '.pipeline_state')


def _pipeline_state_path(model_name):
    return os.path.join(PIPELINE_STATE_DIR, f'{model_name}.json')


def _load_pipeline_state(model_name):
    path = _pipeline_state_path(model_name)
    if not os.path.exists(path):
        return {'model': model_name, 'phases': {}}
    with open(path) as f:
        return json.load(f)


def _save_pipeline_state(model_name, phase, completed):
    state = _load_pipeline_state(model_name)
    state['phases'][phase] = {
        'completed': completed,
        'completed_at': time.strftime('%Y-%m-%dT%H:%M:%S%z', time.localtime()),
    }
    os.makedirs(PIPELINE_STATE_DIR, exist_ok=True)
    with open(_pipeline_state_path(model_name), 'w') as f:
        json.dump(state, f, indent=2)


def _pipeline_all_complete(model_name, required_phases):
    state = _load_pipeline_state(model_name)
    return all(state.get('phases', {}).get(p, {}).get('completed') for p in required_phases)


def _write_quick_report(work_dir, title, quant):
    """Generate perf-only report_quick.json + .html from quick_engine perf data."""
    perf_path = os.path.join(work_dir, 'perf_quick_engine.json')
    if not os.path.exists(perf_path):
        return
    with open(perf_path) as f:
        perf_json = json.load(f)

    from report_table import row_from_perf, RESULTS_TIMING_COLS
    from report_html import write_model_report

    prec_map = {'fp32': 'FP32', 'fp16': 'FP16', 'int8': 'INT8'}
    backend = f'TensorRT ({prec_map.get(quant, quant.upper())})'

    row = row_from_perf(backend, perf_json)
    rows = [row]
    report_stem = os.path.join(work_dir, 'report_quick')
    write_model_report(report_stem, title, rows, RESULTS_TIMING_COLS)


def _run_quick_eval_model(m, args):
    """Run quick-engine perf benchmark for one model (all quants x batch sizes). Never errors."""
    run_eval = os.path.join(PROJECT_DIR, 'run_eval.py')
    for q in args.quant:
        for bs in args.batch_size:
            bs_slug = _bs_slug(bs)
            out_name = f"{m['out']}_{q}_{bs_slug}"
            work_dir = os.path.join(OUTPUT_DIR, out_name)
            engine_path = os.path.join(work_dir, f"{out_name}.engine")

            if not os.path.exists(engine_path):
                _record_error(m['name'], q, 'quick-benchmark', f'Engine not found: {engine_path}', out_name)
                continue

            force = ['--force'] if args.force else []
            ret = _run([
                sys.executable, run_eval,
                '--mode', 'quick-engine',
                '--model-cfg', os.path.join(PROJECT_DIR, 'model_cfgs', m['model']),
                '--engine', engine_path,
                '--work-dir', work_dir,
                '--quant', q, '--device', 'cuda:0',
                '--batch-size', bs,
                *force,
            ])
            if ret.returncode != 0:
                _record_error(m['name'], q, 'quick-benchmark', f'exit code {ret.returncode}', out_name)
                continue

            _write_quick_report(work_dir, f'{m["name"]} [{q}]', q)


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
    run_deploy = os.path.join(PROJECT_DIR, 'run_deploy.py')

    for m in models:
        if args.model and m['name'] not in args.model:
            continue

        shape_cfg = os.path.join(PROJECT_DIR, 'deploy_cfgs', m['shape'])
        model_cfg = os.path.join(PROJECT_DIR, 'model_cfgs', m['model'])
        pth_path = os.path.join(PROJECT_DIR, 'pth', m['pth'])

        if not os.path.exists(pth_path):
            _record_error(m['name'], 'all', 'convert', f'Checkpoint not found: {pth_path}', '')
            if not args.continue_on_error:
                sys.exit(1)
            continue

        for bs in args.batch_size:
            bs_slug = _bs_slug(bs)
            first_q = args.quant[0]
            onnx_name = f"{m['out']}_{first_q}_{bs_slug}.onnx"
            onnx_out = f"{m['out']}_{first_q}_{bs_slug}_onnx"
            onnx_dir = os.path.join(OUTPUT_DIR, onnx_out)
            onnx_path = os.path.join(onnx_dir, onnx_name)

            # Phase 1: export ONNX once per model (first quant's full pipeline)
            if not os.path.exists(onnx_path) or args.force:
                if args.force and os.path.exists(onnx_dir):
                    shutil.rmtree(onnx_dir)
                    print(f'  Removed existing: {onnx_out}')
                os.makedirs(onnx_dir, exist_ok=True)

                first_dir = os.path.join(OUTPUT_DIR, f"{m['out']}_{first_q}_{bs_slug}")
                os.makedirs(first_dir, exist_ok=True)

                if first_q == 'int8':
                    cached_calib = os.path.join(CALIB_CACHE_DIR, f"{m['out']}_int8", 'calib_data.h5')
                    if os.path.exists(cached_calib):
                        shutil.copy2(cached_calib, os.path.join(first_dir, 'calib_data.h5'))
                        print(f'  Using cached calib: {cached_calib}')
                    else:
                        _record_error(m['name'], first_q, 'convert-onnx', f'No cached calib at {cached_calib}', os.path.basename(first_dir))
                        if not args.continue_on_error:
                            sys.exit(1)
                        continue

                sample_img = _find_sample_img()
                cmd = [
                    sys.executable, run_deploy,
                    '--quant', first_q,
                    '--batch-size', bs,
                    '--shape-config', shape_cfg,
                    '--model-cfg', model_cfg,
                    '--checkpoint', pth_path,
                    '--sample-img', sample_img,
                    '--work-dir', first_dir,
                    '--device', 'cuda:0', '--log-level', 'INFO',
                ]
                print(f'\n=== ONNX export + engine: {m["name"]} [{first_q}] [bs={bs}] ===')
                ret = _run(cmd)
                if ret.returncode != 0:
                    _record_error(m['name'], first_q, 'convert-onnx', f'exit code {ret.returncode}', os.path.basename(first_dir))
                    if not args.continue_on_error:
                        sys.exit(1)
                    continue

                # Cache ONNX + metadata to shared folder
                first_onnx = os.path.join(first_dir, f"{m['out']}_{first_q}_{bs_slug}.onnx")
                if os.path.exists(first_onnx):
                    shutil.copy2(first_onnx, onnx_path)
                    print(f'  ONNX cached: {onnx_path}')
                for meta in ('build_info.txt', 'stages.json'):
                    src = os.path.join(first_dir, meta)
                    if os.path.exists(src):
                        shutil.copy2(src, os.path.join(onnx_dir, meta))
                first_deploy_cfg = os.path.join(first_dir, f'deploy_cfg_{first_q}.py')
                if os.path.exists(first_deploy_cfg):
                    shutil.copy2(first_deploy_cfg, os.path.join(onnx_dir, f'deploy_cfg_{first_q}.py'))
            else:
                print(f'  ONNX up to date: {onnx_path}')

            # Phase 2: build engines per quant from shared ONNX (skip for onnx — already exported)
            for q in args.quant:
                if q == 'onnx':
                    continue
                out_name = f"{m['out']}_{q}_{bs_slug}"
                work_dir = os.path.join(OUTPUT_DIR, out_name)

                if args.force and os.path.exists(work_dir) and q != first_q:
                    shutil.rmtree(work_dir)
                    print(f'  Removed existing: {out_name}')
                os.makedirs(work_dir, exist_ok=True)

                if q == 'int8' and q != first_q:
                    cached_calib = os.path.join(CALIB_CACHE_DIR, f"{m['out']}_int8", 'calib_data.h5')
                    if os.path.exists(cached_calib):
                        shutil.copy2(cached_calib, os.path.join(work_dir, 'calib_data.h5'))
                        print(f'  Using cached calib: {cached_calib}')
                    else:
                        _record_error(m['name'], q, 'convert', f'No cached calib at {cached_calib}', out_name)
                        if not args.continue_on_error:
                            sys.exit(1)
                        continue

                engine_path = os.path.join(work_dir, f"{out_name}.engine")
                if not args.force and os.path.exists(engine_path):
                    source_files = [onnx_path, model_cfg, shape_cfg]
                    if q == 'int8':
                        calib = os.path.join(work_dir, 'calib_data.h5')
                        if os.path.exists(calib):
                            source_files.append(calib)
                    engine_mtime = os.path.getmtime(engine_path)
                    stale = any(
                        os.path.getmtime(s) >= engine_mtime
                        for s in source_files if os.path.exists(s)
                    )
                    if not stale:
                        print(f'  Skipping {m["name"]} [{q}] [bs={bs}]: engine is current')
                        continue

                cmd = [
                    sys.executable, run_deploy,
                    '--quant', q,
                    '--batch-size', bs,
                    '--shape-config', shape_cfg,
                    '--model-cfg', model_cfg,
                    '--from-onnx', onnx_path,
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


def cmd_reference_onnx(args):
    """Evaluate reference ONNX models — standalone AP/AR eval, runs before full eval."""
    if not args.reference_onnx:
        return
    print('\n=== Reference ONNX Evaluation (full AP/AR) ===')
    ref_models = args.model if args.model else list(REFERENCE_ONNX.keys())
    for name in ref_models:
        if name not in REFERENCE_ONNX:
            continue
        onnx_path, deploy_dir = REFERENCE_ONNX[name]
        onnx_stem = os.path.splitext(os.path.basename(onnx_path))[0]
        if onnx_stem == 'end2end':
            onnx_stem = os.path.basename(deploy_dir)
        onnx_full = os.path.join(PROJECT_DIR, onnx_path)
        if not os.path.exists(onnx_full):
            msg = f'Reference ONNX not found: {onnx_full}'
            print(f'  {msg}')
            _record_error(name, 'ref-onnx', 'reference-onnx-missing', msg,
                          os.path.join('reference_onnx', onnx_stem))
            continue

        ref_out = os.path.join(OUTPUT_DIR, 'reference_onnx', onnx_stem)
        report_path = os.path.join(ref_out, 'report_onnx.json')
        from reference_onnx_report import has_full_eval_results
        skip_full_eval = (
            has_full_eval_results(ref_out) and os.path.exists(report_path) and not args.force
        )

        os.makedirs(ref_out, exist_ok=True)

        m = next((x for x in load_models() if x['name'] == name), None)
        if not m:
            msg = f'Model not in models.json: {name}'
            print(f'  {msg}')
            _record_error(name, 'ref-onnx', 'reference-onnx-config', msg,
                          os.path.join('reference_onnx', onnx_stem))
            continue

        model_cfg = os.path.join(PROJECT_DIR, 'model_cfgs', m['model'])
        shape_cfg = os.path.join(PROJECT_DIR, 'deploy_cfgs', m['shape'])

        print(f'  Reference ONNX full eval: {name}')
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
            _record_error(name, 'ref-onnx', 'reference-onnx-deploy-cfg',
                          f'exit code {ret.returncode}', os.path.join('reference_onnx', onnx_stem))
            if not args.continue_on_error:
                sys.exit(1)
            continue

        print(f'  Profiling ORT node → execution provider placement')
        ret = _run([
            sys.executable, os.path.join(PROJECT_DIR, 'reference_onnx_ep_profile.py'),
            '--onnx', onnx_full,
            '--work-dir', ref_out,
            '--model-name', name,
        ])
        if ret.returncode != 0:
            _record_error(name, 'ref-onnx', 'reference-onnx-ep-profile',
                          f'exit code {ret.returncode}', os.path.join('reference_onnx', onnx_stem))
            if not args.continue_on_error:
                sys.exit(1)
            continue

        test_cfg = os.path.join(ref_out, '_onnx_eval_cfg.py')
        if skip_full_eval:
            print(f'  Skipping full COCO eval (results + report exist; use --force to re-run)')
        else:
            import time as _time
            from run_eval import _collect_system_info, _write_perf
            from perf_report import PeakVramMonitor

            vram_monitor = PeakVramMonitor()
            vram_monitor.start()
            t0 = _time.time()
            ret = _run([
                sys.executable, '/root/workspace/mmdeploy/tools/test.py',
                test_cfg, model_cfg,
                '--model', onnx_full,
                '--device', 'cuda:0',
                '--work-dir', ref_out,
            ])
            elapsed = _time.time() - t0
            vram_mb = vram_monitor.stop()
            ep_json = os.path.join(ref_out, 'onnxruntime_ep_profile.json')
            if os.path.exists(ep_json):
                with open(ep_json) as f:
                    vram_mb = max(vram_mb, int(json.load(f).get('vram_mb_peak', 0) or 0))
            _write_perf(
                os.path.join(ref_out, 'perf_reference_onnx.json'),
                _collect_system_info(),
                'reference-onnx',
                5000,
                elapsed,
                '1',
                'onnx',
                ret.returncode == 0,
                vram_mb,
            )
            if ret.returncode != 0:
                _record_error(name, 'ref-onnx', 'reference-onnx-eval',
                              f'exit code {ret.returncode}', os.path.join('reference_onnx', onnx_stem))
                if not args.continue_on_error:
                    sys.exit(1)
                continue

        ret = _run([
            sys.executable, os.path.join(PROJECT_DIR, 'reference_onnx_report.py'),
            '--work-dir', ref_out,
            '--model-name', name,
        ])
        if ret.returncode != 0:
            _record_error(name, 'ref-onnx', 'reference-onnx-report',
                          f'exit code {ret.returncode}', os.path.join('reference_onnx', onnx_stem))
            if not args.continue_on_error:
                sys.exit(1)
        else:
            print(f'    Report generated: {report_path}')


def _iter_eval_jobs(args):
    """Yield (model, quant, batch_size, paths) for each model×quant×batch job."""
    for m in load_models():
        if args.model and m['name'] not in args.model:
            continue
        for q in args.quant:
            for bs in args.batch_size:
                bs_slug = _bs_slug(bs)
                out_name = f"{m['out']}_{q}_{bs_slug}"
                yield {
                    'm': m, 'q': q, 'bs': bs, 'out_name': out_name,
                    'work_dir': os.path.join(OUTPUT_DIR, out_name),
                    'engine_path': os.path.join(OUTPUT_DIR, out_name, f"{out_name}.engine"),
                    'model_cfg': os.path.join(PROJECT_DIR, 'model_cfgs', m['model']),
                    'shape_cfg': os.path.join(PROJECT_DIR, 'deploy_cfgs', m['shape']),
                    'pth_path': os.path.join(PROJECT_DIR, 'pth', m['pth']),
                }


def _eval_step_failed(args, job, step, ret, out_name):
    if ret.returncode == 0:
        return False
    _record_error(job['m']['name'], job['q'], step, f'exit code {ret.returncode}', out_name)
    if not args.continue_on_error:
        sys.exit(1)
    return True


def cmd_eval(args):
    try:
        if getattr(args, 'reference_onnx', False):
            cmd_reference_onnx(args)

        force = ['--force'] if args.force else []
        run_eval = os.path.join(PROJECT_DIR, 'run_eval.py')
        diff_metrics = os.path.join(PROJECT_DIR, 'diff_metrics.py')

        jobs = list(_iter_eval_jobs(args))
        if not jobs:
            print('No models matched for eval')
            return

        # Quick benchmark (perf only — FPS, latency, VRAM; never errors)
        print('\n=== Quick benchmark (all models) ===')
        for job in jobs:
            m, q, bs = job['m'], job['q'], job['bs']
            out_name, work_dir = job['out_name'], job['work_dir']
            print(f'\n--- {m["name"]} [{q}] [bs={bs}] ---')

            if not os.path.exists(job['engine_path']):
                _record_error(m['name'], q, 'quick-benchmark', f'Engine not found: {job["engine_path"]}', out_name)
                continue

            ret = _run([
                sys.executable, run_eval,
                '--mode', 'quick-engine',
                '--model-cfg', job['model_cfg'],
                '--engine', job['engine_path'],
                '--work-dir', work_dir,
                '--quant', q, '--device', 'cuda:0',
                '--batch-size', bs,
                *force,
            ])
            if ret.returncode != 0:
                _record_error(m['name'], q, 'quick-benchmark', f'exit code {ret.returncode}', out_name)
                continue

            _write_quick_report(work_dir, f'{m["name"]} [{q}]', q)

        # Phase 2: full COCO eval + report_full.json for every model
        if args.full:
            print('\n=== Full evaluation (all models) ===')
            for job in jobs:
                m, q, bs = job['m'], job['q'], job['bs']
                out_name, work_dir = job['out_name'], job['work_dir']
                print(f'\n--- {m["name"]} [{q}] [bs={bs}] full ---')

                if not os.path.exists(job['engine_path']):
                    continue

                if not args.skip_pth:
                    ret = _run([
                        sys.executable, run_eval,
                        '--mode', 'full-pth',
                        '--model-cfg', job['model_cfg'],
                        '--shape-config', job['shape_cfg'],
                        '--checkpoint', job['pth_path'],
                        '--work-dir', work_dir,
                        '--quant', q, '--device', 'cuda:0',
                        *force,
                    ])
                    if _eval_step_failed(args, job, 'eval-full-pth', ret, out_name):
                        continue

                ret = _run([
                    sys.executable, run_eval,
                    '--mode', 'full-engine',
                    '--model-cfg', job['model_cfg'],
                    '--shape-config', job['shape_cfg'],
                    '--engine', job['engine_path'],
                    '--work-dir', work_dir,
                    '--quant', q, '--device', 'cuda:0',
                    *force,
                ])
                if _eval_step_failed(args, job, 'eval-full-engine', ret, out_name):
                    continue

                if not args.skip_pth:
                    ret = _run([
                        sys.executable, diff_metrics,
                        '--mode', 'full',
                        '--pth', os.path.join(work_dir, 'pth_results.pkl'),
                        '--engine', os.path.join(work_dir, 'engine_results.pkl'),
                        '--perf-pth', os.path.join(work_dir, 'perf_full_pth.json'),
                        '--perf-engine', os.path.join(work_dir, 'perf_full_engine.json'),
                        '--threshold', str(args.threshold),
                        '--ap-delta', str(args.ap_delta),
                        '--report-dir', work_dir,
                        '--report-name', 'report_full.json',
                        '--model-name', f'{m["name"]} [{q}]',
                    ])
                    _eval_step_failed(args, job, 'eval-full-compare', ret, out_name)
    finally:
        from summary import build_summary
        build_summary(OUTPUT_DIR, include_chart=True)


def cmd_all(args):
    try:
        cmd_reference_onnx(args)

        if 'int8' in args.quant:
            calib_args = argparse.Namespace(
                model=args.model, use_comparison_samples=args.use_comparison_samples,
                force=args.force, continue_on_error=args.continue_on_error,
            )
            cmd_calib(calib_args)

        models = load_models()
        filtered = [m for m in models if not args.model or m['name'] in args.model]
        total = len(filtered)

        for idx, m in enumerate(filtered, 1):
            print(f'\n{"=" * 60}')
            print(f'MODEL {idx}/{total}: {m["name"]}')
            print(f'{"=" * 60}')

            required = ['convert', 'quick_eval']
            if args.full_eval:
                required.append('full_eval')

            if _pipeline_all_complete(m['name'], required):
                print(f'  Already complete, skipping')
                continue

            # Convert
            convert_args = argparse.Namespace(
                model=[m['name']], quant=args.quant, batch_size=args.batch_size,
                force=args.force, continue_on_error=args.continue_on_error,
            )
            cmd_convert(convert_args)
            _save_pipeline_state(m['name'], 'convert', True)

            # Quick benchmark (perf only, never errors)
            _run_quick_eval_model(m, args)
            _save_pipeline_state(m['name'], 'quick_eval', True)

            # Full eval
            if args.full_eval:
                eval_args = argparse.Namespace(
                    model=[m['name']], quant=args.quant, batch_size=args.batch_size,
                    full=True, skip_pth=False,
                    reference_onnx=False,
                    threshold=1.0, ap_delta=0.02,
                    force=args.force, continue_on_error=args.continue_on_error,
                )
                cmd_eval(eval_args)
                _save_pipeline_state(m['name'], 'full_eval', True)

            print(f'  \u2713 {m["name"]} complete')

    finally:
        from summary import build_summary
        build_summary(OUTPUT_DIR, include_chart=True)


def cmd_summary(args):
    """Build summary HTML from existing report files."""
    from summary import build_summary
    build_summary(OUTPUT_DIR, include_chart=args.chart)


def _log_container_timezone():
    tz = os.environ.get('TZ', '(not set — UTC default)')
    now = time.strftime('%Y-%m-%d %H:%M:%S %z', time.localtime())
    print(f'Container timezone: TZ={tz}  local_now={now}', flush=True)


def main():
    _log_container_timezone()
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
    _add_continue_error_args(p)

    p = sub.add_parser('convert', help='Convert pth checkpoints to TensorRT engines')
    p.add_argument('--quant', nargs='+', default=['fp32'], choices=['fp32', 'fp16', 'int8', 'onnx'])
    p.add_argument('--model', nargs='+')
    p.add_argument('--batch-size', nargs='+', default=['1'])
    p.add_argument('--force', action='store_true')
    _add_continue_error_args(p)

    p = sub.add_parser('eval', help='Evaluate engines vs PyTorch checkpoints')
    p.add_argument('--model', nargs='+')
    p.add_argument('--quant', nargs='+', default=['fp32'], choices=['fp32', 'fp16', 'int8', 'onnx'])
    p.add_argument('--batch-size', nargs='+', default=['1'])
    p.add_argument('--full', action='store_true')
    p.add_argument('--skip-pth', action='store_true')
    p.add_argument('--reference-onnx', action='store_true',
                   help='Evaluate reference ONNX models alongside TRT engines')
    p.add_argument('--threshold', type=float, default=1.0)
    p.add_argument('--ap-delta', type=float, default=0.02)
    p.add_argument('--force', action='store_true')
    _add_continue_error_args(p)

    p = sub.add_parser('all', help='End-to-end: calib -> convert [-> eval]')
    p.add_argument('--quant', nargs='+', default=['fp32'], choices=['fp32', 'fp16', 'int8', 'onnx'])
    p.add_argument('--model', nargs='+')
    p.add_argument('--batch-size', nargs='+', default=['1'])
    p.add_argument('--use-comparison-samples', action='store_true')
    p.add_argument('--full-eval', action='store_true')
    p.add_argument('--reference-onnx', action='store_true',
                   help='Evaluate reference ONNX models alongside conversion')
    p.add_argument('--force', action='store_true')
    _add_continue_error_args(p)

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
    elapsed = timedelta(seconds=int(time.time() - JOB_START))
    print(f'\nTotal job time: {elapsed}')



if __name__ == '__main__':
    main()
