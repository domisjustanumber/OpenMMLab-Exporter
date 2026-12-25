"""The upstream side of ``parity_topdown.py``, in the export container (Python 3.8).

    python3 /repo/decisions/scripts/parity_upstream_topdown.py <work folder> infer

It runs the decided ``parity_upstream.py`` (ADR-0XHV) with the model builder of the family that
``items.json`` names, in the place of the ``rtmw-wholebody133`` builder.
"""
import importlib
import json
import runpy
import sys

sys.path.insert(0, "/repo")
from openmmlab_exporter.families import package_name, rtmw_wholebody133  # noqa: E402

family = json.load(open(sys.argv[1] + "/items.json"))["family"]
builder = importlib.import_module(package_name(family) + ".model")
rtmw_wholebody133.model = sys.modules[rtmw_wholebody133.__name__ + ".model"] = builder
runpy.run_path("/repo/decisions/scripts/parity_upstream.py", run_name="__main__")
