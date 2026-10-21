"""Re-run PyTorch fp32 baselines through exporter.validation. usage: run_baselines.py <batch> <model_id>..."""
import json
import sys

from exporter import docker_runner, models, validation

batch = int(sys.argv[1])
weights_source = docker_runner.ensure_image(build=False)
coco_cache = models.resolve_coco_cache()
for model_id in sys.argv[2:]:
    identity = models.MODEL_BY_ID[model_id]
    try:
        result = validation.get_or_create_source_baseline(
            identity, batch, coco_cache=coco_cache, weights_source=weights_source
        )
        status = "PASS"
    except validation.BaselineMismatchError as exc:
        result = json.loads(validation.baseline_cache_path(identity, batch).read_text())
        status = f"FAIL ({exc})"
    print(
        f"BASELINE {model_id} b{batch}: ap={result['ap']:.4f} ar={result['ar']:.4f} "
        f"published={identity.published_ap} cached={result['from_cache']} {status}",
        flush=True,
    )
