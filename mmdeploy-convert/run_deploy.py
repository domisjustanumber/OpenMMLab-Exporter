import sys
import os
import argparse
import shutil
import json
import subprocess
import re
import time

BACKENDS = {
    'fp32': '/root/workspace/mmdeploy/configs/_base_/backends/tensorrt.py',
    'fp16': '/root/workspace/mmdeploy/configs/_base_/backends/tensorrt-fp16.py',
    'int8': '/root/workspace/mmdeploy/configs/_base_/backends/tensorrt-int8.py',
    'onnx': '/root/workspace/mmdeploy/configs/_base_/backends/onnxruntime.py',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--quant', required=True, choices=list(BACKENDS.keys()))
    parser.add_argument('--shape-config', required=True)
    parser.add_argument('--model-cfg', required=True)
    parser.add_argument('--checkpoint', default='')
    parser.add_argument('--sample-img', default='')
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--log-level', default='INFO')
    parser.add_argument('--create-calib', action='store_true',
                        help='Generate calibration data (only valid with --quant int8)')
    parser.add_argument('--cfg-options', nargs='*', default=[],
                        help='Additional model config overrides for deploy.py')
    parser.add_argument('--calib-img-dir', default='',
                        help='Override val_dataloader img dir for calibration (requires --create-calib)')
    parser.add_argument('--calib-ann-file', default='',
                        help='Override val_dataloader ann file for calibration')
    parser.add_argument('--batch-size', default='1',
                        help='Batch size: "N" for fixed, or "min,opt,max" for dynamic range')
    parser.add_argument('--force', action='store_true',
                        help='Delete existing engine/ONNX files before conversion')
    parser.add_argument('--from-onnx', default='',
                        help='Skip pytorch2onnx; build engine from this ONNX file')
    args = parser.parse_args()

    from_onnx = bool(args.from_onnx)

    if not from_onnx:
        if not args.checkpoint:
            print('ERROR: --checkpoint required when --from-onnx is not set')
            sys.exit(1)
        if not args.sample_img:
            print('ERROR: --sample-img required when --from-onnx is not set')
            sys.exit(1)

    if args.create_calib and args.quant != 'int8':
        print('ERROR: --create-calib is only valid with --quant int8')
        sys.exit(1)

    if args.create_calib and from_onnx:
        print('ERROR: --create-calib is not supported with --from-onnx (calibration requires full pipeline)')
        sys.exit(1)

    if from_onnx and not os.path.exists(args.from_onnx):
        print(f'ERROR: --from-onnx file not found: {args.from_onnx}')
        sys.exit(1)

    os.makedirs(args.work_dir, exist_ok=True)

    if args.force:
        for f in os.listdir(args.work_dir):
            if f.endswith('.engine') or f.endswith('.onnx'):
                os.remove(os.path.join(args.work_dir, f))
                print(f'  Removed existing: {f}')

    import mmengine
    backend_cfg = mmengine.Config.fromfile(BACKENDS[args.quant])
    shape_cfg = mmengine.Config.fromfile(args.shape_config)
    deploy_cfg = mmengine.Config(backend_cfg.to_dict())
    deploy_cfg.merge_from_dict(shape_cfg.to_dict())

    if args.batch_size != '1':
        parts = [int(x.strip()) for x in args.batch_size.split(',')]
        if len(parts) == 1:
            min_b, opt_b, max_b = parts[0], parts[0], parts[0]
        elif len(parts) == 3:
            min_b, opt_b, max_b = parts[0], parts[1], parts[2]
        else:
            print('ERROR: --batch-size must be "N" (fixed) or "min,opt,max" (dynamic)')
            sys.exit(1)
        for mi in deploy_cfg.backend_config.get('model_inputs', []):
            for name, shapes in mi.get('input_shapes', {}).items():
                if 'min_shape' in shapes: shapes['min_shape'][0] = min_b
                if 'opt_shape' in shapes: shapes['opt_shape'][0] = opt_b
                if 'max_shape' in shapes: shapes['max_shape'][0] = max_b
        print(f'Batch size: min={min_b} opt={opt_b} max={max_b}')

    base_name = os.path.basename(args.work_dir.rstrip('/'))
    deploy_cfg.onnx_config.save_file = f'{base_name}.onnx'

    if args.quant == 'int8':
        if args.create_calib:
            deploy_cfg.calib_config = dict(create_calib=True)
            deploy_cfg.calib_config['calib_file'] = '/tmp/calib_file.h5'
            print('Calibration mode: will generate new calibration data')
        else:
            calib_path = os.path.join(args.work_dir, 'calib_data.h5')
            if not os.path.exists(calib_path):
                calib_path = os.path.join(args.work_dir, 'calib_file.h5')
            if not os.path.exists(calib_path):
                print(f'ERROR: calib_data.h5/calib_file.h5 not found in {args.work_dir}')
                print('Run generate_calib.ps1 first to generate calibration data.')
                sys.exit(1)
            deploy_cfg.calib_config = dict(
                calib_file='calib_data.h5',
                create_calib=False)
            print(f'Using calibration file: {calib_path}')

    temp_cfg = os.path.join(args.work_dir, '_deploy_cfg.py')
    deploy_cfg.dump(temp_cfg)

    start_time = time.time()
    stages = {}
    exit_code = 0

    if from_onnx:
        onnx_src = args.from_onnx
        target_onnx = os.path.join(args.work_dir, f'{base_name}.onnx')
        end2end_onnx = os.path.join(args.work_dir, 'end2end.onnx')

        shutil.copy2(onnx_src, target_onnx)
        if end2end_onnx != target_onnx:
            shutil.copy2(onnx_src, end2end_onnx)
        print(f'Copied ONNX from {onnx_src}')

        from mmdeploy.backend.tensorrt.onnx2tensorrt import onnx2tensorrt
        try:
            onnx2tensorrt(
                args.work_dir, 'end2end.engine', 0, deploy_cfg, end2end_onnx,
                device=args.device,
            )
            elapsed = time.time() - start_time
            print(f'Engine built from ONNX in {elapsed:.1f}s')
            stages['from_onnx'] = round(elapsed, 2)
            stages['total_wall_sec'] = round(elapsed, 2)
        except Exception as e:
            elapsed = time.time() - start_time
            exit_code = 1
            print(f'onnx2tensorrt failed: {e}')
            import traceback
            traceback.print_exc()
    else:
        model_cfg_path = args.model_cfg
        if args.calib_img_dir and args.create_calib:
            model_cfg = mmengine.Config.fromfile(args.model_cfg)
            if args.calib_ann_file:
                mmengine.Config.merge_from_dict(model_cfg.test_dataloader.dataset,
                                                dict(ann_file=args.calib_ann_file))
            mmengine.Config.merge_from_dict(model_cfg.test_dataloader.dataset,
                                            dict(data_prefix=dict(img=args.calib_img_dir)))
            model_cfg_path = os.path.join(args.work_dir, '_model_cfg.py')
            with open(model_cfg_path, 'w') as f:
                f.write(f"_base_ = ['{args.model_cfg}']\n")
                f.write('test_dataloader = dict(\n')
                f.write(f"    dataset=dict(data_prefix=dict(img='{args.calib_img_dir}'))")
                if args.calib_ann_file:
                    f.write(f",\n    ann_file='{args.calib_ann_file}'")
                f.write(')\n')
            print(f'Calibration override: img={args.calib_img_dir}')

        deploy_py = '/root/workspace/mmdeploy/tools/deploy.py'
        cmd = (
            f'python3 {deploy_py} '
            f'{temp_cfg} {model_cfg_path} {args.checkpoint} '
            f'{args.sample_img} '
        )
        if args.cfg_options:
            cmd += f'--cfg-options {" ".join(args.cfg_options)} '
        cmd += (
            f'--work-dir {args.work_dir} '
            f'--device {args.device} '
            f'--log-level {args.log_level}'
        )
        print(f'Running: {cmd}')
        result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
        elapsed = time.time() - start_time
        print(result.stdout[-3000:] if len(result.stdout) > 3000 else result.stdout)
        if result.stderr:
            print(result.stderr[-1000:] if len(result.stderr) > 1000 else result.stderr)

        stage_start = {}
        for line in result.stdout.split('\n'):
            ts_match = re.match(r'^\d{2}/\d{2} (\d{2}:\d{2}:\d{2})', line)
            m_start = re.search(r'Start pipeline ([^\s]+)', line)
            m_finish = re.search(r'Finish pipeline ([^\s]+)', line)
            if ts_match and m_start:
                name = m_start.group(1).split('.')[-1]
                stage_start[name] = ts_match.group(1)
            elif ts_match and m_finish:
                name = m_finish.group(1).split('.')[-1]
                if name in stage_start:
                    def to_secs(t):
                        parts = [int(x) for x in t.split(':')]
                        return parts[0] * 3600 + parts[1] * 60 + parts[2]
                    duration = to_secs(ts_match.group(1)) - to_secs(stage_start[name])
                    if duration >= 0:
                        stages[name] = round(duration, 2)
                    del stage_start[name]
        stages['total_wall_sec'] = round(elapsed, 2)
        exit_code = result.returncode

        if args.create_calib:
            tmp_calib = '/tmp/calib_file.h5'
            if os.path.exists(tmp_calib):
                target_calib = os.path.join(args.work_dir, 'calib_data.h5')
                shutil.copy2(tmp_calib, target_calib)
                print(f'Copied calibration data from {tmp_calib} to {target_calib}')
            else:
                print('WARNING: /tmp/calib_file.h5 not found after calibration')

    stages_path = os.path.join(args.work_dir, 'stages.json')
    with open(stages_path, 'w') as f:
        json.dump(stages, f, indent=2)
    print(f'Wrote stage timings to {stages_path}')

    if exit_code != 0:
        print(f'Conversion failed with exit code {exit_code}')
        sys.exit(exit_code)

    engine_file = os.path.join(args.work_dir, 'end2end.engine')
    if os.path.exists(engine_file):
        os.rename(engine_file, os.path.join(args.work_dir, f'{base_name}.engine'))
        print(f'Renamed engine to {base_name}.engine')

    saved_onnx = os.path.join(args.work_dir, f'{base_name}.onnx')
    if os.path.exists(saved_onnx):
        print(f'ONNX saved as {base_name}.onnx')

    if from_onnx:
        end2end_onnx = os.path.join(args.work_dir, 'end2end.onnx')
        if os.path.exists(end2end_onnx) and end2end_onnx != saved_onnx:
            os.remove(end2end_onnx)

    deploy_cfg_file = os.path.join(args.work_dir, f'deploy_cfg_{args.quant}.py')
    deploy_cfg.dump(deploy_cfg_file)
    print(f'Saved deploy config to deploy_cfg_{args.quant}.py')

    build_info_path = os.path.join(args.work_dir, 'build_info.txt')
    with open(build_info_path, 'w') as f:
        f.write(f'model_name: {base_name}\n')
        f.write(f'quantization: {args.quant}\n')
        f.write(f'batch_size: {args.batch_size}\n')
        f.write(f'device: {args.device}\n')
        f.write(f'from_onnx: {args.from_onnx or "(full pipeline)"}\n')
        f.write(f'\n')
        f.write(f'Configs used to generate this model:\n')
        f.write(f'  shape template: {args.shape_config}\n')
        f.write(f'  model config:   {args.model_cfg}\n')
        if not from_onnx:
            f.write(f'  checkpoint:     {args.checkpoint}\n')
            f.write(f'  sample image:   {args.sample_img}\n')
        else:
            f.write(f'  onnx source:    {args.from_onnx}\n')
        f.write(f'\n')
        f.write(f'Full deploy config: deploy_cfg_{args.quant}.py\n')
        f.write(f'For complete metadata see: deploy.json, detail.json, pipeline.json\n')
    print(f'Saved build_info.txt')

    os.remove(temp_cfg)
    print('Done.')


if __name__ == '__main__':
    main()
