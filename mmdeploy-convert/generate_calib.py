import sys
import os
import shutil
import argparse
import re


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--shape-config', required=True)
    parser.add_argument('--model-cfg', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--sample-img', required=True)
    parser.add_argument('--work-dir', required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--log-level', default='INFO')
    parser.add_argument('--batch-size', default='1',
                        help='Batch size for deploy.py: "N" or "min,opt,max"')
    parser.add_argument('--cache-name', required=True,
                        help='Cache directory name under calib_cache/')
    parser.add_argument('--use-comparison-samples', action='store_true',
                        help='Use data/comparison_samples/ for calibration')
    parser.add_argument('--force', action='store_true',
                        help='Remove cached calibration data before re-generating')
    args = parser.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)

    old_calib = os.path.join(args.work_dir, 'calib_data.h5')
    if os.path.exists(old_calib):
        os.remove(old_calib)

    if args.force:
        cache_dir = os.path.join('/data/calib_cache', args.cache_name)
        cached_file = os.path.join(cache_dir, 'calib_data.h5')
        if os.path.exists(cached_file):
            os.remove(cached_file)
            print(f'  Removed cached calib: {cached_file}')

    if args.use_comparison_samples:
        cmp_ann = 'data/comparison_samples/annotations.json'
        if not os.path.exists(cmp_ann):
            print(f'ERROR: {cmp_ann} not found — run: docker run rtmdet-cloud select')
            sys.exit(1)

        cfg_name = os.path.basename(args.model_cfg)
        if re.match(r'rtmdet_.+\.py$', cfg_name) and 'coco-person' not in cfg_name:
            print(f'WARNING: {cfg_name} is an 80-class detection model, but comparison_samples/'
                  ' contains only person annotations. Calibration will use only images with'
                  ' person annotations, producing a biased subset. Consider omitting'
                  ' --use-comparison-samples for this model, or switch to the default'
                  ' full val2017 dataloader.')

        print(f'Using comparison samples for calibration ({cmp_ann})')

        model_cfg_path = os.path.join(args.work_dir, '_calib_model_cfg.py')
        with open(model_cfg_path, 'w') as f:
            f.write(f"_base_ = ['{args.model_cfg}']\n")
            f.write("data_root = ''\n")
            f.write('test_dataloader = dict(\n')
            f.write(f"    dataset=dict(ann_file='{cmp_ann}',\n")
            f.write(f"    data_prefix=dict(img='data/comparison_samples/')))\n")
    else:
        print('Using full val_dataloader for calibration')
        model_cfg_path = args.model_cfg

    cmd = (
        f'python3 /data/run_deploy.py '
        f'--quant int8 '
        f'--batch-size {args.batch_size} '
        f'--create-calib '
        f'--shape-config {args.shape_config} '
        f'--model-cfg {model_cfg_path} '
        f'--checkpoint {args.checkpoint} '
        f'--sample-img {args.sample_img} '
        f'--work-dir {args.work_dir} '
        f'--device {args.device} '
        f'--log-level {args.log_level}'
    )

    print(f'Running: {cmd}')
    ret = os.system(cmd)
    if ret != 0:
        print(f'run_deploy.py failed with exit code {ret}')
        sys.exit(ret)

    calib_path = os.path.join(args.work_dir, 'calib_data.h5')
    if not os.path.exists(calib_path):
        calib_path = os.path.join(args.work_dir, 'calib_file.h5')
    if not os.path.exists(calib_path):
        print(f'ERROR: calib_data.h5 not found in {args.work_dir}')
        sys.exit(1)

    cache_dir = os.path.join('/data/calib_cache', args.cache_name)
    os.makedirs(cache_dir, exist_ok=True)
    shutil.copy2(calib_path, os.path.join(cache_dir, 'calib_data.h5'))
    print(f'\nSaved calibration data to {cache_dir}/calib_data.h5')


if __name__ == '__main__':
    main()
