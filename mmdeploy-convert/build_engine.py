import sys, os
sys.path.insert(0, '/root/workspace/mmdeploy')
from mmdeploy.backend.tensorrt.onnx2tensorrt import onnx2tensorrt
import mmengine

work_dir = sys.argv[1]
deploy_cfg_path = sys.argv[2]
device = sys.argv[3] if len(sys.argv) > 3 else 'cuda:0'

deploy_cfg = mmengine.Config.fromfile(deploy_cfg_path)
onnx_path = os.path.join(work_dir, 'end2end.onnx')
onnx2tensorrt(work_dir, 'end2end.engine', 0, deploy_cfg, onnx_path, device=device)
print('\nEngine built successfully:', os.path.join(work_dir, 'end2end.engine'))
