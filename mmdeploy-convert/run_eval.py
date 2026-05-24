"""Evaluate a pth checkpoint or TensorRT engine against the val_dataloader.

Modes:
  quick-pth/quick-engine — per-image inference on 200 comparison samples.
      Saves raw predictions as JSON.
  full-pth/full-engine   — mmpose/mmdet/mmdeploy tools/test.py on all 5000
      val2017 images. Saves COCO results as .pkl.

Writes perf_<mode>.json with system info + images/sec timing alongside results.

Usage:
  python3 run_eval.py --mode quick-pth   --model-cfg <path> --work-dir <path>
      --checkpoint <path> [--device cuda:0]

  python3 run_eval.py --mode quick-engine --model-cfg <path> --work-dir <path>
      --engine <path> [--device cuda:0]

  python3 run_eval.py --mode full-pth    --model-cfg <path> --shape-config <path>
      --work-dir <path> --checkpoint <path> [--quant int8] [--device cuda:0]

  python3 run_eval.py --mode full-engine --model-cfg <path> --shape-config <path>
      --work-dir <path> --engine <path> [--quant int8] [--device cuda:0]
"""
import sys, os, time, json, argparse, subprocess, platform
import numpy as np

BACKENDS = {
    'fp32': '/root/workspace/mmdeploy/configs/_base_/backends/tensorrt.py',
    'fp16': '/root/workspace/mmdeploy/configs/_base_/backends/tensorrt-fp16.py',
    'int8': '/root/workspace/mmdeploy/configs/_base_/backends/tensorrt-int8.py',
}

TOOL_MAP = {
    'pth_pose': '/root/workspace/mmpose/tools/test.py',
    'pth_det':  '/root/workspace/mmdet/tools/test.py',
    'engine':   '/root/workspace/mmdeploy/tools/test.py',
}

MODE_RESULT = {
    'quick-pth':    'quick_pth.json',
    'quick-engine': 'quick_engine.json',
    'quick-onnx':   'quick_onnx.json',
    'full-pth':     'pth_results.pkl',
    'full-engine':  'engine_results.pkl',
}

MODE_PERF = {
    'quick-pth':    'perf_quick_pth.json',
    'quick-engine': 'perf_quick_engine.json',
    'quick-onnx':   'perf_quick_onnx.json',
    'full-pth':     'perf_full_pth.json',
    'full-engine':  'perf_full_engine.json',
}

COMPARISON_ANN = 'data/comparison_samples/annotations.json'
COMPARISON_IMG = 'data/comparison_samples/'


def _collect_system_info():
    info = {'cpu_model': 'unknown', 'gpu_model': 'unknown',
            'gpu_driver': 'unknown', 'cuda_version': 'unknown',
            'tensorrt_version': 'unknown'}
    try:
        info['cpu_model'] = platform.processor() or 'unknown'
    except Exception:
        pass
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,driver_version',
             '--format=csv,noheader'], text=True, timeout=10).strip()
        if out:
            parts = [p.strip() for p in out.split(',')]
            info['gpu_model'] = parts[0] if len(parts) > 0 else 'unknown'
            info['gpu_driver'] = parts[1] if len(parts) > 1 else 'unknown'
    except Exception:
        pass
    try:
        import torch
        info['cuda_version'] = torch.version.cuda or 'unknown'
    except Exception:
        pass
    try:
        import tensorrt
        info['tensorrt_version'] = tensorrt.__version__
    except Exception:
        pass
    return info


def _write_perf(perf_path, info, mode, num_images, total_time, batch_spec, precision, results_exist, vram_mb=0):
    try:
        parts = [int(x.strip()) for x in batch_spec.split(',')]
        opt_batch = parts[1] if len(parts) >= 2 else parts[0]
    except Exception:
        opt_batch = 1
    perf = {
        'system': info,
        'eval': {
            'mode': mode,
            'num_images': num_images,
            'total_time_sec': round(total_time, 2),
            'images_per_sec': round(num_images / total_time, 2) if total_time > 0 else 0,
            'batch_size': opt_batch,
            'precision': precision,
            'results_exist': results_exist,
            'vram_mb': vram_mb,
        }
    }
    os.makedirs(os.path.dirname(perf_path), exist_ok=True)
    with open(perf_path, 'w') as f:
        json.dump(perf, f, indent=2)
    print(f'Wrote performance data to {perf_path}')


def _is_current(result_path, source_path):
    if not os.path.exists(result_path):
        return False
    if not os.path.exists(source_path):
        return False
    return os.path.getmtime(result_path) > os.path.getmtime(source_path)


def _run_quick_pth(args, result_path, perf_path, system_info, is_pose):
    """Run per-image inference using mmpose/mmdet direct APIs on comparison samples."""
    if not os.path.exists(COMPARISON_ANN):
        print(f'ERROR: {COMPARISON_ANN} not found — run select_comparison_samples.ps1 first')
        sys.exit(1)

    with open(COMPARISON_ANN) as f:
        ann = json.load(f)

    images = ann.get('images', [])
    if not images:
        print(f'ERROR: no images in {COMPARISON_ANN}')
        sys.exit(1)

    source = args.checkpoint
    num_images = len(images)

    results_exist = os.path.exists(result_path)
    if results_exist and not args.force:
        # Check if any image in the JSON has predictions (simple freshness check)
        if os.path.getmtime(result_path) > os.path.getmtime(source):
            print(f'Skipping quick-pth (results current): {result_path}')
            _write_perf(perf_path, system_info, args.mode, num_images, 0, args.batch_size, args.quant, True)
            sys.exit(0)

    import mmengine
    model_cfg = mmengine.Config.fromfile(args.model_cfg)
    if is_pose:
        from mmpose.apis import init_model, inference_topdown
        model = init_model(model_cfg, source, device=args.device)
    else:
        from mmdet.apis import init_detector, inference_detector
        model = init_detector(model_cfg, source, device=args.device)

    results = {}
    start = time.time()

    for img_info in images:
        fname = img_info.get('file_name', '')
        img_path = os.path.join(COMPARISON_IMG, fname)
        if not os.path.exists(img_path):
            continue

        if is_pose:
            img_anns = [a for a in ann.get('annotations', []) if a['image_id'] == img_info['id']]
            if img_anns:
                bbox = img_anns[0]['bbox']
                preds = inference_topdown(model, img_path, bbox)
                kpt_arr = []
                for kp in preds.pred_instances.keypoints[0].tolist():
                    kpt_arr.extend(kp)
                results[fname] = kpt_arr
        else:
            preds = inference_detector(model, img_path)
            if hasattr(preds, 'pred_instances'):
                boxes = preds.pred_instances.bboxes.tolist()
                scores = preds.pred_instances.scores.tolist()
                combined = [b + [s] for b, s in zip(boxes, scores)]
                results[fname] = combined if combined else []
            else:
                results[fname] = preds.tolist() if hasattr(preds, 'tolist') else []

    elapsed = time.time() - start

    try:
        import torch
        vram_mb = int(torch.cuda.max_memory_allocated() / (1024 * 1024))
    except Exception:
        vram_mb = 0

    with open(result_path, 'w') as f:
        json.dump(results, f)
    print(f'Saved {len(results)} predictions to {result_path}')

    _write_perf(perf_path, system_info, args.mode, len(results), elapsed, args.batch_size, args.quant, True, vram_mb)


def _run_quick_engine(args, result_path, perf_path, system_info):
    """Run per-image inference using mmdeploy's inference pipeline on comparison samples."""
    if not os.path.exists(COMPARISON_ANN):
        print(f'ERROR: {COMPARISON_ANN} not found — run select_comparison_samples.ps1 first')
        sys.exit(1)

    if not os.path.exists(args.engine):
        print(f'ERROR: engine not found: {args.engine}')
        sys.exit(1)

    with open(COMPARISON_ANN) as f:
        ann = json.load(f)

    images = ann.get('images', [])
    if not images:
        print(f'ERROR: no images in {COMPARISON_ANN}')
        sys.exit(1)

    source = args.engine
    num_images = len(images)

    results_exist = os.path.exists(result_path)
    if results_exist and not args.force:
        if os.path.getmtime(result_path) > os.path.getmtime(source):
            print(f'Skipping quick-engine (results current): {result_path}')
            _write_perf(perf_path, system_info, args.mode, num_images, 0, args.batch_size, args.quant, True)
            sys.exit(0)

    import mmengine as mmeng
    from mmdeploy.utils import get_input_shape, load_config
    from mmdeploy.apis.utils import build_task_processor

    deploy_cfg_dir = os.path.dirname(args.engine)
    deploy_cfg_py = os.path.join(deploy_cfg_dir, f'deploy_cfg_{args.quant}.py')
    if os.path.exists(deploy_cfg_py):
        deploy_cfg_path = deploy_cfg_py
    else:
        deploy_json = os.path.join(deploy_cfg_dir, 'deploy.json')
        if not os.path.exists(deploy_json):
            is_pose_task = 'pose' in (args.model_cfg or '').lower() or 'pose' in (args.shape_config or '').lower()
            try: parts = [int(x.strip()) for x in args.batch_size.split(',')]; bs = parts[1] if len(parts) >= 2 else parts[0]
            except Exception: bs = 1
            deploy_meta = {
                'version': '1.3.1',
                'task': 'PoseDetector' if is_pose_task else 'ObjectDetector',
                'models': [{
                    'name': 'end2end', 'net': os.path.basename(args.engine), 'weights': '',
                    'backend': 'tensorrt',
                    'precision': args.quant.upper() if args.quant == 'int8' else ('FP16' if args.quant == 'fp16' else 'FP32'),
                    'batch_size': bs, 'dynamic_shape': False,
                }], 'customs': [],
            }
            with open(deploy_json, 'w') as f: json.dump(deploy_meta, f, indent=2)
            print(f'Wrote deploy.json to {deploy_cfg_dir}')
        deploy_cfg_path = deploy_json

    deploy_cfg, model_cfg = load_config(deploy_cfg_path, args.model_cfg)
    task_processor = build_task_processor(model_cfg, deploy_cfg, args.device)
    model = task_processor.build_backend_model([args.engine])
    input_shape = get_input_shape(deploy_cfg)
    print(f'Engine loaded for quick inference')

    import torch

    results = {}
    processed = 0
    start = time.time()

    for img_info in images:
        fname = img_info.get('file_name', '')
        img_path = os.path.join(COMPARISON_IMG, fname)
        if not os.path.exists(img_path):
            continue
        try:
            model_inputs, _ = task_processor.create_input(img_path, input_shape)
            with torch.no_grad():
                pred = model.test_step(model_inputs)
            if hasattr(pred, 'pred_instances') and pred.pred_instances is not None:
                pi = pred.pred_instances
                if hasattr(pi, 'keypoints') and pi.keypoints is not None:
                    results[fname] = [[float(v) for v in kp] for kp in pi.keypoints[0].tolist()]
                elif hasattr(pi, 'bboxes') and pi.bboxes is not None:
                    b = pi.bboxes.tolist()
                    s = pi.scores.tolist() if hasattr(pi, 'scores') and pi.scores is not None else [1.0] * len(b)
                    results[fname] = [[float(x) for x in bx] + [float(sc)] for bx, sc in zip(b, s)]
                else:
                    results[fname] = []
            elif isinstance(pred, list):
                items = []
                for x in pred:
                    if hasattr(x, 'pred_instances') and x.pred_instances is not None:
                        pi = x.pred_instances
                        if hasattr(pi, 'bboxes') and pi.bboxes is not None:
                            b = pi.bboxes.tolist()
                            s = pi.scores.tolist() if hasattr(pi, 'scores') and pi.scores is not None else [1.0] * len(b)
                            items.extend([[float(n) for n in bx] + [float(sc)] for bx, sc in zip(b, s)])
                    elif hasattr(x, 'tolist'):
                        items.append(x.tolist())
                    else:
                        items.append(x)
                results[fname] = items
            elif isinstance(pred, dict):
                for v in pred.values():
                    if hasattr(v, 'tolist'):
                        results[fname] = v.tolist()
                        break
                    if hasattr(v, 'pred_instances') and v.pred_instances is not None:
                        pi = v.pred_instances
                        if hasattr(pi, 'bboxes') and pi.bboxes is not None:
                            results[fname] = [[float(n) for n in bx] for bx in pi.bboxes.tolist()]
                        break
                if fname not in results:
                    results[fname] = []
            elif hasattr(pred, 'tolist'):
                results[fname] = pred.tolist()
            else:
                results[fname] = []
            processed += 1
        except Exception as e:
            print(f'WARNING: engine inference failed for {fname}: {e}')

    elapsed = time.time() - start

    try:
        import torch
        vram_mb = int(torch.cuda.max_memory_allocated() / (1024 * 1024))
    except Exception:
        vram_mb = 0

    with open(result_path, 'w') as f:
        json.dump(results, f)
    print(f'Saved {processed} predictions to {result_path}')

    _write_perf(perf_path, system_info, args.mode, processed, elapsed, args.batch_size, args.quant, True, vram_mb)


def _run_quick_onnx(args, result_path, perf_path, system_info):
    """Run per-image inference using mmdeploy's inference_model on an ONNX file."""
    if not os.path.exists(COMPARISON_ANN):
        print(f'ERROR: {COMPARISON_ANN} not found')
        sys.exit(1)
    if not os.path.exists(args.engine):
        print(f'ERROR: ONNX file not found: {args.engine}')
        sys.exit(1)

    with open(COMPARISON_ANN) as f:
        ann = json.load(f)
    images = ann.get('images', [])
    if not images:
        print(f'ERROR: no images in {COMPARISON_ANN}')
        sys.exit(1)

    source = args.engine
    num_images = len(images)

    if _is_current(result_path, source) and not args.force:
        print(f'Skipping quick-onnx (results current): {result_path}')
        _write_perf(perf_path, system_info, args.mode, num_images, 0, args.batch_size, args.quant, True)
        sys.exit(0)

    from mmdeploy.apis import inference_model

    results = {}
    processed = 0
    start = time.time()

    for img_info in images:
        fname = img_info.get('file_name', '')
        img_path = os.path.join(COMPARISON_IMG, fname)
        if not os.path.exists(img_path):
            continue
        try:
            pred = inference_model(args.model_cfg, args.engine, img_path, device=args.device)
            if hasattr(pred, 'pred_instances') and pred.pred_instances is not None:
                pi = pred.pred_instances
                if hasattr(pi, 'keypoints') and pi.keypoints is not None:
                    results[fname] = [[float(v) for v in kp] for kp in pi.keypoints[0].tolist()]
                elif hasattr(pi, 'bboxes') and pi.bboxes is not None:
                    b = pi.bboxes.tolist()
                    s = pi.scores.tolist() if hasattr(pi, 'scores') and pi.scores is not None else [1.0] * len(b)
                    results[fname] = [[float(x) for x in bx] + [float(sc)] for bx, sc in zip(b, s)]
                else:
                    results[fname] = []
            elif isinstance(pred, list):
                items = []
                for x in pred:
                    if hasattr(x, 'pred_instances') and x.pred_instances is not None:
                        pi = x.pred_instances
                        if hasattr(pi, 'bboxes') and pi.bboxes is not None:
                            b = pi.bboxes.tolist()
                            s = pi.scores.tolist() if hasattr(pi, 'scores') and pi.scores is not None else [1.0] * len(b)
                            items.extend([[float(n) for n in bx] + [float(sc)] for bx, sc in zip(b, s)])
                results[fname] = items
            else:
                results[fname] = []
            processed += 1
        except Exception as e:
            print(f'WARNING: ONNX inference failed for {fname}: {e}')

    elapsed = time.time() - start

    try:
        import torch
        vram_mb = int(torch.cuda.max_memory_allocated() / (1024 * 1024))
    except Exception:
        vram_mb = 0

    with open(result_path, 'w') as f:
        json.dump(results, f)
    print(f'Saved {processed} predictions to {result_path}')

    _write_perf(perf_path, system_info, args.mode, processed, elapsed, args.batch_size, args.quant, True, vram_mb)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', required=True,
                        choices=('quick-pth', 'quick-engine', 'quick-onnx', 'full-pth', 'full-engine'))
    parser.add_argument('--model-cfg', required=True)
    parser.add_argument('--shape-config')
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--quant', default='int8', choices=list(BACKENDS.keys()))
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--checkpoint')
    parser.add_argument('--engine')
    parser.add_argument('--batch-size', default='1',
                        help='Batch size for perf metadata')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    is_pose = ('pose' in (args.shape_config or '').lower() if args.shape_config
               else 'pose' in (args.model_cfg or '').lower())
    perf_path = os.path.join(args.work_dir, MODE_PERF[args.mode])
    result_path = os.path.join(args.work_dir, MODE_RESULT[args.mode])
    system_info = _collect_system_info()

    if args.mode == 'quick-pth':
        if not args.checkpoint:
            print('ERROR: --checkpoint required for quick-pth mode')
            sys.exit(1)
        _run_quick_pth(args, result_path, perf_path, system_info, is_pose)
        return

    if args.mode == 'quick-engine':
        if not args.engine:
            print('ERROR: --engine required for quick-engine mode')
            sys.exit(1)
        _run_quick_engine(args, result_path, perf_path, system_info)
        return

    if args.mode == 'quick-onnx':
        if not args.engine:
            print('ERROR: --engine required for quick-onnx mode (path to .onnx file)')
            sys.exit(1)
        _run_quick_onnx(args, result_path, perf_path, system_info)
        return

    # full modes
    if args.mode == 'full-pth':
        if not args.checkpoint:
            print('ERROR: --checkpoint required for full-pth mode')
            sys.exit(1)
        source = args.checkpoint
        if _is_current(result_path, source) and not args.force:
            print(f'Skipping full-pth eval (results current): {result_path}')
            _write_perf(perf_path, system_info, args.mode, 5000, 0, 1, args.quant, True)
            sys.exit(0)
        tool = TOOL_MAP['pth_pose'] if is_pose else TOOL_MAP['pth_det']
        cmd = (
            f'python3 {tool} '
            f'{args.model_cfg} {args.checkpoint} '
            f'--out {result_path} '
            f'--device {args.device}'
        )

    else:  # full-engine
        if not args.engine:
            print('ERROR: --engine required for full-engine mode')
            sys.exit(1)
        source = args.engine
        if _is_current(result_path, source) and not args.force:
            print(f'Skipping full-engine eval (results current): {result_path}')
            _write_perf(perf_path, system_info, args.mode, 5000, 0, 1, args.quant, True)
            sys.exit(0)

        import mmengine
        backend_cfg = mmengine.Config.fromfile(BACKENDS[args.quant])
        shape_cfg = mmengine.Config.fromfile(args.shape_config)
        merged = mmengine.Config(backend_cfg.to_dict())
        merged.merge_from_dict(shape_cfg.to_dict())
        temp_cfg = os.path.join(args.work_dir, '_eval_deploy.py')
        merged.dump(temp_cfg)

        cmd = (
            f'python3 {TOOL_MAP["engine"]} '
            f'{temp_cfg} {args.model_cfg} '
            f'--model {args.engine} '
            f'--out {result_path} '
            f'--device {args.device}'
        )

    print(f'Running: {cmd}')
    start = time.time()
    ret = os.system(cmd)
    elapsed = time.time() - start
    _write_perf(perf_path, system_info, args.mode, 5000, elapsed, args.batch_size, args.quant,
                os.path.exists(result_path))
    sys.exit(ret)


if __name__ == '__main__':
    main()
