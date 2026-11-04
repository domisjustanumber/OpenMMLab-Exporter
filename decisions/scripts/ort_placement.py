import json, sys, time, glob, os
from collections import defaultdict
import numpy as np
import onnxruntime as o
o.preload_dlls()
so = o.SessionOptions()
so.enable_profiling = True
so.profile_file_prefix = os.path.join(sys.argv[2], "ort_prof")
so.log_severity_level = 3
s = o.InferenceSession(sys.argv[1], so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
x = np.random.rand(1, 3, 640, 640).astype(np.float32)
for _ in range(10):
    s.run(None, {"input": x})
prof = s.end_profiling()
events = json.load(open(prof))
by = defaultdict(lambda: [0, 0, set()])
for e in events:
    a = e.get("args", {})
    if e.get("cat") == "Node" and "provider" in a and e["name"].endswith("_kernel_time"):
        key = (a["op_name"], a["provider"])
        by[key][0] += e["dur"]; by[key][1] += 1
total = sum(v[0] for v in by.values())
for (op, prov), (dur, n, _) in sorted(by.items(), key=lambda kv: -kv[1][0])[:12]:
    print(f"{op:22s} {prov:24s} {dur/10/1000:7.2f} ms/run  {100*dur/total:5.1f}%")
print("CPU-placed ops:", sorted({op for (op, prov) in by if prov.startswith("CPU")}))
