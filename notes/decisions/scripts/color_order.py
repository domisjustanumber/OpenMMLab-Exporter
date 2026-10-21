"""Print the resolved data_preprocessor channel order for every detector config (runs in the container)."""
import sys

sys.path.insert(0, "/repo")
from mmengine import Config

from exporter import models

for identity in models.RTMDET_MODELS:
    for kind, name in (("baseline", identity.baseline_model_cfg), ("export", identity.model_cfg)):
        cfg = Config.fromfile(f"/repo/mmdeploy-convert/model_cfgs/{name}", import_custom_modules=False)
        dp = cfg.model.data_preprocessor
        print(
            f"ORDER {identity.model_id:22s} {kind:8s} bgr_to_rgb={dp.get('bgr_to_rgb', False)!s:5s} "
            f"mean={list(dp.mean)} std={list(dp.std)}",
            flush=True,
        )
