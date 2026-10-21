"""Per-variant validation reports and the run-level overview report.

Each exported ONNX artifact gets adjacent ``<name>.report.json`` and
``<name>.report.html`` comparing the PyTorch fp32 baseline with the converted
ONNX model on COCO val2017, plus an export-environment block. A run ends with
``exports/report-overview-<UTCstamp>.{json,html}`` aggregating all variants.

Mirrors Ultralytics-Exporter/yolo_report.py, minus the batch-conversion
content (no ``batch_size_converts_successfully`` anywhere).
"""

from __future__ import annotations

import html
import json
import os
import platform
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from exporter import models, project_version

REQUIRED_ARTIFACT_KEY = "onnx_path"
_HOST_PACKAGES = ("onnx", "onnxruntime", "numpy", "pyyaml")


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def human_filesize(num_bytes: int | None) -> str | None:
    if num_bytes is None:
        return None
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"  # pragma: no cover


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# completeness / resume
# ---------------------------------------------------------------------------


def reports_complete(artifact_path: Path) -> bool:
    """A variant is complete when both report files exist and the JSON parses."""
    json_path = models.report_json_path(artifact_path)
    html_path = models.report_html_path(artifact_path)
    if not json_path.is_file() or not html_path.is_file():
        return False
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and REQUIRED_ARTIFACT_KEY in payload.get("artifact", {})


def load_report(artifact_path: Path) -> dict | None:
    try:
        payload = json.loads(models.report_json_path(artifact_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------


def collect_host_environment() -> dict:
    packages = {}
    for name in _HOST_PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    gpu = None
    try:
        import onnxruntime as ort

        gpu = {
            "device": 0,
            "name": ort.get_device(),
            "cuda_version": None,
            "driver_version": None,
            "onnxruntime_providers": ort.get_available_providers(),
        }
    except Exception:
        gpu = None
    return {
        "date": _utc_now().isoformat(),
        "project_version": project_version(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu,
        "packages": packages,
    }


def merge_environment(host: dict, container: dict | None) -> dict:
    merged = dict(host)
    if not container:
        return merged
    gpu = container.get("gpu") or host.get("gpu")
    merged["gpu"] = gpu
    merged["packages"] = {**host.get("packages", {}), **container.get("packages", {})}
    return merged


# ---------------------------------------------------------------------------
# per-variant payload
# ---------------------------------------------------------------------------


def build_report_payload(
    *,
    identity: models.RtmModelIdentity,
    batch_size: int,
    precision: str,
    artifact_path: Path,
    performance: dict,
    environment: dict,
) -> dict:
    artifact_path = Path(artifact_path)
    size = artifact_path.stat().st_size if artifact_path.is_file() else None
    return {
        "artifact": {
            "model_id": f"{identity.model_id}_b{batch_size}_{precision}",
            "base_model_id": identity.model_id,
            "display_name": models.variant_display_name(identity, batch_size, precision),
            "role": identity.role,
            "role_label": identity.role_label,
            "family": identity.family,
            "size_key": identity.size_key,
            "precision": precision,
            "batch_size": batch_size,
            "weights": str(identity.weights_path),
            "onnx_path": str(artifact_path),
            "sidecar_path": str(models.sidecar_path(identity.family)),
            "report_json_path": str(models.report_json_path(artifact_path)),
            "report_html_path": str(models.report_html_path(artifact_path)),
            "filesize_bytes": size,
            "filesize_human": human_filesize(size),
            "sha256": sha256_file(artifact_path) if artifact_path.is_file() else None,
        },
        "performance": performance,
        "environment": environment,
        "notes": [dict(note) for note in NOTES],
    }


# ---------------------------------------------------------------------------
# HTML rendering
# ---------------------------------------------------------------------------

_CSS = """
body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif; margin: 2rem auto; max-width: 1100px; padding: 0 1rem; color: #222; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin-top: 1.6rem; }
table { border-collapse: collapse; width: 100%; margin: 0.6rem 0 1rem; }
th, td { border: 1px solid #ddd; padding: 0.35rem 0.6rem; text-align: left; font-size: 0.9rem; }
th { background: #f5f5f5; cursor: pointer; user-select: none; }
tr:nth-child(even) { background: #fafafa; }
.meta { color: #666; font-size: 0.85rem; }
.note { color: #666; font-size: 0.85rem; }
"""

_SORTER_JS = """
<script>
function sortTable(table, col) {
  const tbody = table.tBodies[0];
  const rows = Array.from(tbody.rows);
  const asc = table.getAttribute('data-sort-col') != col || table.getAttribute('data-sort-dir') == 'desc';
  rows.sort((a, b) => {
    const av = a.cells[col].getAttribute('data-sort-value') || a.cells[col].textContent.trim();
    const bv = b.cells[col].getAttribute('data-sort-value') || b.cells[col].textContent.trim();
    const an = parseFloat(av), bn = parseFloat(bv);
    const cmp = (!isNaN(an) && !isNaN(bn)) ? an - bn : av.localeCompare(bv);
    return asc ? cmp : -cmp;
  });
  rows.forEach(r => tbody.appendChild(r));
  table.setAttribute('data-sort-col', col);
  table.setAttribute('data-sort-dir', asc ? 'asc' : 'desc');
}
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('table.sortable').forEach(table => {
    Array.from(table.tHead.rows[0].cells).forEach((cell, col) =>
      cell.addEventListener('click', () => sortTable(table, col)));
  });
});
</script>
"""


def _esc(value) -> str:
    return html.escape("" if value is None else str(value))


def _cell(value, sort_value=None) -> str:
    sort = f' data-sort-value="{_esc(sort_value)}"' if sort_value is not None else ""
    return f"<td{sort}>{_esc(value)}</td>"


def _metric(value, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def _html_document(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n<html><head><meta charset='utf-8'>"
        f"<title>{_esc(title)}</title><style>{_CSS}</style></head><body>{body}"
        f"{_SORTER_JS}</body></html>\n"
    )


def _validation_detail_rows(prefix: str, block: dict) -> list[str]:
    rows = []
    labels = {
        "from_cache": "Baseline from cache",
        "cache_path": "Baseline cache path",
        "batching_policy": "Batching policy",
        "static_batch_size": "Static batch size",
        "full_image_count": "Full image count",
        "evaluated_image_count": "Evaluated image count",
        "dropped_image_count": "Dropped image count",
        "dropped_percent": "Dropped percent",
        "dataset": "Dataset",
    }
    for key, label in labels.items():
        if key in block and block[key] is not None:
            rows.append(f"<tr><th>{_esc(prefix)}: {_esc(label)}</th><td>{_esc(block[key])}</td></tr>")
    return rows


# Caveats surfaced with every report (JSON ``notes`` + HTML) so accuracy and
# throughput numbers are not read in isolation.
NOTES: tuple[dict, ...] = (
    {
        "id": "nms",
        "title": "NMS is applied outside the ONNX graph",
        "text": (
            "Detectors are exported from the upstream mmdet/mmpose configs and the exporter cuts "
            "mmdeploy's NMS tail off the graph, so the artifact emits every anchor point's decoded "
            "box (boxes) and sigmoid class scores (class_logits, or scores for person-only "
            "models). NMS runs on the host as the sidecar's decode block declares, with the "
            "upstream test_cfg values (COCO: score > 0.001, class-wise NMS IoU 0.65, top 300; "
            "person: score > 0.05, IoU 0.6, top 100). ONNX AP/AR are measured host-side on the "
            "GPU with exactly that decode, so they are what a sidecar consumer gets. Pose models "
            "contain no NMS."
        ),
    },
    {
        "id": "fps_scope",
        "title": "FPS is end to end, comparable with NMS-free models",
        "text": (
            "FPS = 1000 / (preprocess + inference + postprocess) per image on CPU ONNX Runtime, "
            "the same stages Ultralytics reports for YOLO26. preprocess is normalization and "
            "layout (the letterbox is timed separately and excluded, as Ultralytics' dataloader "
            "excludes it); postprocess is the sidecar's selection: nms decode with onnxruntime's "
            "NonMaxSuppression at the runtime default threshold "
            "(max(nms.score_threshold, confidence_threshold_default)) plus unprojection. The "
            "per-stage times are in performance.converted.speed_breakdown_ms."
        ),
    },
    {
        "id": "batch_size",
        "title": "Throughput depends on batch size",
        "text": (
            "FPS and ms-per-image are measured at this artifact's fixed batch size (CPU ONNX "
            "Runtime, drop-last), and the PyTorch baseline is evaluated at the same batch size. "
            "Throughput scales strongly with batch size, so FPS is only comparable between runs "
            "at the same batch size; a fixed batch also drops the trailing dataset remainder "
            "(see the drop-last counts)."
        ),
    },
)


def _notes_html(notes) -> str:
    if not notes:
        return ""
    items = "".join(
        f"<h3>{_esc(note.get('title'))}</h3><p class='note'>{_esc(note.get('text'))}</p>"
        for note in notes
    )
    return f"<h2>Notes &amp; Caveats</h2>{items}"


def render_report_html(payload: dict) -> str:
    artifact = payload["artifact"]
    performance = payload["performance"]
    environment = payload["environment"]
    pytorch = performance.get("pytorch", {})
    converted = performance.get("converted", {})
    pose = artifact["role_label"] == "pose"

    rows = []
    for label, block in (("PyTorch (fp32 baseline)", pytorch), ("Converted ONNX", converted)):
        detail = block.get("metrics_detail", {}) or {}
        if pose:
            rows.append(
                f"<tr><td>{_esc(label)}</td>{_cell(_metric(detail.get('pose_ap')), detail.get('pose_ap'))}"
                f"{_cell(_metric(detail.get('pose_ar')), detail.get('pose_ar'))}"
                f"{_cell(_metric(block.get('fps'), 2), block.get('fps'))}"
                f"{_cell(_metric(block.get('speed_ms_per_image'), 3), block.get('speed_ms_per_image'))}</tr>"
            )
        else:
            rows.append(
                f"<tr><td>{_esc(label)}</td>{_cell(_metric(detail.get('box_ap') if 'box_ap' in detail else block.get('ap')), block.get('ap'))}"
                f"{_cell(_metric(detail.get('box_ar') if 'box_ar' in detail else block.get('ar')), block.get('ar'))}"
                f"{_cell(_metric(block.get('fps'), 2), block.get('fps'))}"
                f"{_cell(_metric(block.get('speed_ms_per_image'), 3), block.get('speed_ms_per_image'))}</tr>"
            )

    pytorch_size = None
    weights_path = Path(artifact["weights"])
    if weights_path.is_file():
        pytorch_size = human_filesize(weights_path.stat().st_size)
    size_row = (
        f"<tr><td>File size</td><td>{_esc(pytorch_size or '—')}</td>"
        f"<td>{_esc(artifact['filesize_human'] or '—')}</td><td></td><td></td></tr>"
    )

    gpu = environment.get("gpu") or {}
    env_rows = [
        f"<tr><th>GPU</th><td>{_esc(gpu.get('name'))}</td></tr>",
        f"<tr><th>CUDA version</th><td>{_esc(gpu.get('cuda_version'))}</td></tr>",
        f"<tr><th>Driver</th><td>{_esc(gpu.get('driver_version'))}</td></tr>",
        f"<tr><th>ONNX Runtime providers</th><td>{_esc(', '.join(gpu.get('onnxruntime_providers') or []))}</td></tr>",
        f"<tr><th>Date</th><td>{_esc(environment.get('date'))}</td></tr>",
        f"<tr><th>Project version</th><td>{_esc(environment.get('project_version'))}</td></tr>",
        f"<tr><th>Python</th><td>{_esc(environment.get('python_version'))}</td></tr>",
        f"<tr><th>Platform</th><td>{_esc(environment.get('platform'))}</td></tr>",
    ]
    for name, version in sorted((environment.get("packages") or {}).items()):
        env_rows.append(f"<tr><th>{_esc(name)}</th><td>{_esc(version)}</td></tr>")
    env_rows.extend(_validation_detail_rows("PyTorch", pytorch))
    env_rows.extend(_validation_detail_rows("ONNX", converted))

    body = (
        f"<h1>Export Report: {_esc(artifact['display_name'])} ({_esc(artifact['role_label'])})</h1>"
        f"<p class='meta'>{_esc(artifact['model_id'])} · batch {_esc(artifact['batch_size'])} · "
        f"{_esc(artifact['precision'])} · {_esc(performance.get('dataset', ''))}</p>"
        "<h2>Performance</h2>"
        "<table class='sortable'><thead><tr><th>Model</th><th>AP</th><th>AR</th><th>FPS</th>"
        "<th>Speed (ms/img)</th></tr></thead><tbody>"
        + "".join(rows) + size_row +
        "</tbody></table>"
        + _notes_html(payload.get("notes"))
        + "<h2>Export Environment</h2><table>" + "".join(env_rows) + "</table>"
    )
    return _html_document(f"Export Report: {artifact['display_name']}", body)


# ---------------------------------------------------------------------------
# writers
# ---------------------------------------------------------------------------


def write_report_files(payload: dict) -> tuple[Path, Path]:
    artifact_path = Path(payload["artifact"]["onnx_path"])
    json_path = models.report_json_path(artifact_path)
    html_path = models.report_html_path(artifact_path)
    _atomic_write_text(json_path, json.dumps(payload, indent=2))
    _atomic_write_text(html_path, render_report_html(payload))
    return json_path, html_path


# ---------------------------------------------------------------------------
# overview
# ---------------------------------------------------------------------------


def _overview_row(payload: dict, model_format: str) -> dict:
    artifact = payload["artifact"]
    performance = payload["performance"]
    if model_format == "PyTorch":
        block = performance.get("pytorch", {})
        model_path = artifact["weights"]
        weights = Path(model_path)
        size = weights.stat().st_size if weights.is_file() else None
    else:
        block = performance.get("converted", {})
        model_path = artifact["onnx_path"]
        size = artifact.get("filesize_bytes")
    return {
        "model_name": artifact["display_name"],
        "model_id": artifact["model_id"],
        "model_format": model_format,
        "role": artifact["role"],
        "role_label": artifact["role_label"],
        "family": artifact["family"],
        "size_key": artifact["size_key"],
        "precision": artifact["precision"],
        "batch_size": artifact["batch_size"],
        "model_path": model_path,
        "report_html_path": artifact["report_html_path"],
        "ap": block.get("ap"),
        "ar": block.get("ar"),
        "fps": block.get("fps"),
        "filesize_bytes": size,
        "filesize_human": human_filesize(size),
    }


def build_overview_payload(payloads: list[dict]) -> dict:
    rows = []
    for payload in payloads:
        rows.append(_overview_row(payload, "PyTorch"))
        rows.append(_overview_row(payload, "ONNX"))
    return {
        "generated_at": _utc_now().isoformat(),
        "environment": payloads[0]["environment"] if payloads else collect_host_environment(),
        "rows": rows,
    }


def render_overview_html(payload: dict) -> str:
    headers = ["Model", "Format", "Precision", "Batch", "AP", "AR", "FPS", "File size"]

    def table(title: str, role_label: str) -> str:
        rows = [r for r in payload["rows"] if r["role_label"] == role_label]
        if not rows:
            return ""
        body_rows = []
        for row in rows:
            name_cell = (
                f"<td data-sort-value='{_esc(row['model_name'])}'>"
                f"<a href='{_esc(row['report_href'])}'>{_esc(row['model_name'])}</a></td>"
            )
            body_rows.append(
                f"<tr>{name_cell}{_cell(row['model_format'])}{_cell(row['precision'])}"
                f"{_cell(row['batch_size'], row['batch_size'])}{_cell(_metric(row['ap']), row['ap'])}"
                f"{_cell(_metric(row['ar']), row['ar'])}{_cell(_metric(row['fps'], 2), row['fps'])}"
                f"{_cell(row['filesize_human'])}</tr>"
            )
        header_html = "".join(f"<th>{h}</th>" for h in headers)
        return (
            f"<h2>{_esc(title)}</h2><table class='sortable'><thead><tr>{header_html}</tr></thead>"
            f"<tbody>{''.join(body_rows)}</tbody></table>"
        )

    body = (
        f"<h1>RTMDet/RTMW Export Overview</h1>"
        f"<p class='meta'>Generated {_esc(payload['generated_at'])}</p>"
        "<p class='note'>PyTorch rows report the fp32 source baseline; ONNX rows report the "
        "converted artifact. AP/AR measured on COCO val2017. ONNX FPS is end to end on CPU "
        "ONNX Runtime (preprocess + inference + the sidecar's NMS decode at its default "
        "threshold), comparable with NMS-free models such as YOLO26, and depends on the batch "
        "size. See each variant's report for details.</p>"
        + table("Detector Conversions", "detection")
        + table("Pose Estimator Conversions", "pose")
    )
    return _html_document("RTMDet/RTMW Export Overview", body)


def write_overview(
    exports_root: Path,
    payloads: list[dict],
) -> tuple[Path, Path]:
    payload = build_overview_payload(payloads)
    exports_root = Path(exports_root)
    for row in payload["rows"]:
        report_html = Path(row["report_html_path"])
        row["report_href"] = (
            Path(os.path.relpath(report_html, exports_root)).as_posix()
            if report_html.is_absolute()
            else row["report_html_path"]
        )
    stamp = _utc_now().strftime("%Y%m%dT%H%M%SZ")
    json_path = Path(exports_root) / f"report-overview-{stamp}.json"
    html_path = Path(exports_root) / f"report-overview-{stamp}.html"
    _atomic_write_text(json_path, json.dumps(payload, indent=2))
    _atomic_write_text(html_path, render_overview_html(payload))
    return json_path, html_path
