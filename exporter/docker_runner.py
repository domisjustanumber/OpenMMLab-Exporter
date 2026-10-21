"""Docker orchestration: the published exporter image and the in-container workers.

Workers are plain python scripts under exporter/worker/ invoked with the repository
mounted at /repo and (optionally) the COCO val2017 cache mounted read-only at
/repo/coco_cache. The image has no ENTRYPOINT.

Published image (plan section 6, D24-D32). The image is ``<DOCKER_REPOSITORY>:df-<sha12>``,
where sha12 is the start of the sha256 of mmdeploy-convert/Dockerfile.exporter, so a checkout
always wants the tag of its own Dockerfile. It is built in two parts:

1. a base image from Dockerfile.exporter (toolchain, no weights), tagged locally only;
2. a generated weights Dockerfile (build/docker/) that starts FROM the base and adds one
   reproducible ``COPY --link --chmod=0644`` layer per checkpoint of the download_files.py
   manifest, plus two labels: the Dockerfile sha256 and a ``{filename: sha256}`` weights index.

The image is the only weights root at run time (/data/pth). mmdeploy-convert/pth/ is a build
input. Only manifest files whose sha256 matches the hash prefix in their filename are baked
(D30). A rebuild first recovers missing weights from the existing image (D29). Every rebuild is
published (docker push); a failed push only warns, and a later run retries it.

Every Docker call goes through ``_docker`` so tests can replace it.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from exporter import models

DOCKERFILE = models.MMDEPLOY_DIR / "Dockerfile.exporter"
DOWNLOADER = models.MMDEPLOY_DIR / "download_files.py"
CONTAINER_REPO = "/repo"
CONTAINER_COCO = "/repo/coco_cache"
CONTAINER_PTH = models.CONTAINER_PTH
DOCKERFILE_LABEL = "openmmlab-exporter.dockerfile-sha256"
WEIGHTS_LABEL = "openmmlab-exporter.weights-sha256"
BASE_REPOSITORY = "openmmlab-exporter-base"
LATEST_TAG = "latest"
CONTAINERD_SNAPSHOTTER = "io.containerd.snapshotter.v1"
SOURCE_DATE_EPOCH = "0"

# Emits {filename: sha256} for /data/pth as JSON. Only for images without the weights label.
_HASH_PTH_SCRIPT = (
    "import glob,hashlib,json,os,sys;"
    "d=sys.argv[1];"
    "print(json.dumps({os.path.basename(p):hashlib.sha256(open(p,'rb').read()).hexdigest()"
    " for p in sorted(glob.glob(os.path.join(d,'*.pth')))}))"
)

CLASSIC_STORE_HELP = """error: this machine must build the image, but Docker is not using the containerd image store.
  With the classic store, `docker push` recompresses layers and the per-checkpoint layers
  stop being reproducible (plan D32). Machines that only pull do not need this.

  Docker Desktop -> Settings -> General -> enable "Use containerd for pulling and storing images"
  -> Apply & restart. Images in the classic store are not migrated; pull or rebuild afterwards.
  (Docker Engine: set {"features": {"containerd-snapshotter": true}} in /etc/docker/daemon.json.)"""


# ---------------------------------------------------------------------------
# Low-level Docker access
# ---------------------------------------------------------------------------


def _echo(text: str) -> None:
    """Print streamed tool output. Characters the console encoding lacks become ``?``.

    Docker and pip print progress bars with Unicode box characters. A Windows console or a
    redirected stdout often uses cp1252, and a plain ``print`` then raises ``UnicodeEncodeError``
    in the middle of a build.
    """
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    sys.stdout.write(text.encode(encoding, errors="replace").decode(encoding, errors="replace"))
    sys.stdout.flush()


def _docker(
    args: list[str], *, env: Mapping[str, str] | None = None, stream: bool = False
) -> subprocess.CompletedProcess[str]:
    """Run ``docker <args>``. ``stream`` echoes the output while it runs."""
    command = ["docker", *args]
    run_env = None if env is None else {**os.environ, **env}
    try:
        if not stream:
            return subprocess.run(
                command, capture_output=True, text=True, env=run_env,
                encoding="utf-8", errors="replace",
            )
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            env=run_env, encoding="utf-8", errors="replace",
        )
        assert process.stdout is not None
        lines: list[str] = []
        for line in process.stdout:
            lines.append(line)
            _echo(line)
        return subprocess.CompletedProcess(command, process.wait(), "".join(lines), "")
    except FileNotFoundError:
        return subprocess.CompletedProcess(command, 127, "", "docker executable not found")


def _tail(result: subprocess.CompletedProcess[str], lines: int = 20) -> str:
    return "\n".join((result.stdout + result.stderr).splitlines()[-lines:])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dockerfile_sha256() -> str:
    """sha256 of the checkout's Dockerfile.exporter."""
    return _sha256_file(DOCKERFILE)


def image_ref() -> str:
    """The image this checkout wants: ``<repository>:df-<first 12 of the Dockerfile sha256>``."""
    return f"{models.DOCKER_REPOSITORY}:df-{dockerfile_sha256()[:12]}"


def latest_ref() -> str:
    return f"{models.DOCKER_REPOSITORY}:{LATEST_TAG}"


def base_ref() -> str:
    """Local-only tag of the weights-free base image."""
    return f"{BASE_REPOSITORY}:df-{dockerfile_sha256()[:12]}"


def docker_build_dir() -> Path:
    return Path(models.BUILD_ROOT) / "docker"


# ---------------------------------------------------------------------------
# The manifest (D30)
# ---------------------------------------------------------------------------


def _load_downloader() -> Any:
    spec = importlib.util.spec_from_file_location("openmmlab_download_files", DOWNLOADER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def manifest_checkpoints() -> dict[str, str]:
    """The download_files.py manifest: ``{filename: url}``. Only these files are ever baked."""
    return dict(_load_downloader().CHECKPOINTS)


def embedded_hash_prefix(name: str) -> str | None:
    return _load_downloader().embedded_hash_prefix(name)


def _hash_matches_name(name: str, sha256: str) -> bool:
    prefix = embedded_hash_prefix(name)
    return prefix is None or sha256.startswith(prefix)


def host_weights_index(*, warn: bool = True) -> dict[str, str]:
    """sha256 of every manifest checkpoint in models.PTH_DIR that passes its hash-prefix check.

    Other .pth files, and manifest files whose bytes do not match the hash in their name,
    are ignored with a warning: they are never compared, baked or published (D30).
    """
    manifest = manifest_checkpoints()
    index: dict[str, str] = {}
    if not models.PTH_DIR.is_dir():
        return index
    for path in sorted(models.PTH_DIR.glob("*.pth")):
        if path.name not in manifest:
            if warn:
                print(f"warning: ignoring {path.name}: not in the download_files.py manifest")
            continue
        sha = _sha256_file(path)
        if not _hash_matches_name(path.name, sha):
            if warn:
                print(f"warning: ignoring {path.name}: sha256 does not match the hash in its name")
            continue
        index[path.name] = sha
    return index


# ---------------------------------------------------------------------------
# Inspecting images (local and registry)
# ---------------------------------------------------------------------------


def _inspect_local(ref: str) -> dict | None:
    """``docker image inspect`` as a dict, or None when the image is not local."""
    result = _docker(["image", "inspect", ref])
    if result.returncode != 0:
        return None
    try:
        parsed = json.loads(result.stdout)
    except json.JSONDecodeError:
        return None
    return parsed[0] if isinstance(parsed, list) and parsed else None


def _labels(inspected: dict | None) -> dict[str, str]:
    return dict(((inspected or {}).get("Config") or {}).get("Labels") or {})


def _label_weights(labels: Mapping[str, str]) -> dict[str, str] | None:
    raw = labels.get(WEIGHTS_LABEL)
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _registry_labels(ref: str) -> dict[str, str] | None:
    """Labels of ``ref`` in the registry without pulling, or None when the tag is absent."""
    result = _docker(
        ["buildx", "imagetools", "inspect", ref, "--format", "{{json .Image.Config.Labels}}"]
    )
    if result.returncode != 0:
        return None
    try:
        parsed = json.loads(result.stdout.strip() or "null")
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def image_exists() -> bool:
    return _inspect_local(image_ref()) is not None


def image_id() -> str | None:
    """Image ID (``sha256:...``), or None when the image is absent."""
    return (_inspect_local(image_ref()) or {}).get("Id") or None


def image_dockerfile_sha256() -> str | None:
    """Dockerfile sha256 the local image was built from, or None."""
    return _labels(_inspect_local(image_ref())).get(DOCKERFILE_LABEL) or None


def image_weights_index(ref: str | None = None) -> dict[str, str]:
    """sha256 of every checkpoint baked into the image, keyed by name.

    Reads the weights label. Only an image without the label is hashed with ``docker run``.
    """
    ref = ref or image_ref()
    indexed = _label_weights(_labels(_inspect_local(ref)))
    if indexed is not None:
        return indexed
    result = _docker([
        "run", "--rm", "--entrypoint", "python3", ref, "-c", _HASH_PTH_SCRIPT, CONTAINER_PTH,
    ])
    if result.returncode != 0:
        raise RuntimeError(
            f"could not read the weights baked at {CONTAINER_PTH}:\n{_tail(result)}"
        )
    return json.loads(result.stdout.strip() or "{}")


def lookup_weights_index(ref: str | None = None) -> dict[str, str] | None:
    """The weights label of ``ref``, from the local image or else from the registry. Read only.

    Nothing is pulled, run or built (D31). Returns None when neither the local image nor the
    registry has a weights label for the tag.
    """
    ref = ref or image_ref()
    local = _inspect_local(ref)
    if local is not None:
        indexed = _label_weights(_labels(local))
        if indexed is not None:
            return indexed
    registry = _registry_labels(ref)
    return _label_weights(registry) if registry is not None else None


def _repo_digest(inspected: dict | None) -> str | None:
    for entry in (inspected or {}).get("RepoDigests") or []:
        repository, _, digest = entry.partition("@")
        if repository == models.DOCKER_REPOSITORY and digest:
            return digest
    return None


def _registry_digest(ref: str) -> str | None:
    """Manifest digest of ``ref`` in the registry, or None when the tag is absent or unreachable."""
    result = _docker(["buildx", "imagetools", "inspect", ref, "--format", "{{json .Manifest}}"])
    if result.returncode != 0:
        return None
    try:
        digest = json.loads(result.stdout).get("digest")
    except (json.JSONDecodeError, AttributeError):
        return None
    return digest if isinstance(digest, str) and digest.startswith("sha256:") else None


def is_published(ref: str, inspected: dict | None) -> bool:
    """True when the registry holds exactly the local image of ``ref``.

    A local ``RepoDigests`` entry does not prove a push: the containerd image store records the
    manifest digest of a local build there too (seen on the first real build, 2026-10-21).
    """
    local = _repo_digest(inspected)
    return local is not None and _registry_digest(ref) == local


def uses_containerd_store() -> bool:
    result = _docker(["info", "--format", "{{json .DriverStatus}}"])
    return result.returncode == 0 and CONTAINERD_SNAPSHOTTER in result.stdout


def image_record(index: Mapping[str, str] | None = None) -> dict:
    """Plain data about the local image, for reports (plan section 4, change 1)."""
    ref = image_ref()
    inspected = _inspect_local(ref)
    digest = _repo_digest(inspected)
    weights = dict(index) if index is not None else (_label_weights(_labels(inspected)) or {})
    return {
        "image": models.DOCKER_REPOSITORY,
        "tag": ref.split(":", 1)[1],
        "digest": digest,
        "dockerfile_sha256": dockerfile_sha256(),
        "published": is_published(ref, inspected),
        "weights": weights,
    }


# ---------------------------------------------------------------------------
# Weights bookkeeping
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WeightsSource:
    """The weights a container will read.

    ``index`` is what is baked into the image: authoritative, because that is what workers
    open. ``host_index`` is the manifest part of the checkout's pth/ folder.
    """

    image_id: str | None
    index: Mapping[str, str]
    host_index: Mapping[str, str]
    host_compared: bool

    def sha256(self, filename: str) -> str | None:
        """sha256 of a baked weight, falling back to the checkout copy."""
        return self.index.get(filename) or self.host_index.get(filename)


@dataclass(frozen=True)
class WeightsDrift:
    """Difference between the weights baked into the image and the checkout."""

    only_in_host: frozenset[str]
    only_in_image: frozenset[str]
    changed: frozenset[str]

    @property
    def is_clean(self) -> bool:
        return not (self.only_in_host or self.only_in_image or self.changed)


def weights_drift(host_index: Mapping[str, str], image_index: Mapping[str, str]) -> WeightsDrift:
    """Classify how the checkout's weights differ from the image's."""
    host_names = set(host_index)
    image_names = set(image_index)
    return WeightsDrift(
        only_in_host=frozenset(host_names - image_names),
        only_in_image=frozenset(image_names - host_names),
        changed=frozenset(
            name for name in host_names & image_names if host_index[name] != image_index[name]
        ),
    )


def _conflicts(host: Mapping[str, str], image: Mapping[str, str]) -> list[str]:
    return sorted(n for n in host if n in image and host[n] != image[n])


def _conflict_error(names: list[str]) -> str:
    return "\n".join([
        f"error: {len(names)} weight(s) in {models.PTH_DIR} have the same name as a weight in "
        f"the {image_ref()} image but different bytes:",
        *[f"    {name}" for name in names[:10]],
        "",
        "  A name must keep its bytes. Delete the odd copies and fetch the originals:",
        "    python mmdeploy-convert/download_files.py",
    ])


# ---------------------------------------------------------------------------
# Dry-run planning (D31)
# ---------------------------------------------------------------------------


@dataclass
class ImagePlan:
    """What the image workflow would do. Built from read-only checks only."""

    ref: str
    actions: list[str] = field(default_factory=list)
    error: str | None = None
    will_build: bool = False

    def render(self) -> str:
        lines = [f"image {self.ref}:"]
        lines += [f"  - {action}" for action in (self.actions or ["nothing to do"])]
        if self.error:
            lines += ["  " + line for line in self.error.splitlines()]
        return "\n".join(lines)


def _required_missing(required: Iterable[str], index: Mapping[str, str] | None) -> list[str]:
    """Manifest checkpoints that the run needs and the image label lacks (D29)."""
    manifest = manifest_checkpoints()
    return sorted(name for name in set(required) if name in manifest and name not in (index or {}))


def plan_image(*, build: bool = True, rebuild: bool = False, required: Iterable[str] = ()) -> ImagePlan:
    """Describe what ensure_image would do. Nothing is pulled, copied, downloaded, built or pushed."""
    required = list(required)
    ref = image_ref()
    plan = ImagePlan(ref)
    host = host_weights_index(warn=False)
    local = _inspect_local(ref)
    index: dict[str, str] | None = None
    if local is not None:
        plan.actions.append("use the local image")
        index = _label_weights(_labels(local))
        if index is None:
            plan.actions.append("hash the baked weights with docker run (image has no weights label)")
            index = {}
    else:
        registry = _registry_labels(ref)
        if registry is None:
            plan.actions.append(f"tag {ref} is not in the registry")
        else:
            plan.actions.append(f"pull {ref}")
            index = _label_weights(registry) or {}
    missing = sorted(host)
    if index is not None:
        conflicts = _conflicts(host, index)
        if conflicts:
            plan.error = _conflict_error(conflicts)
            return plan
        missing = sorted(set(host) - set(index))
        if missing and local is not None:
            registry = _registry_labels(ref)
            published = _label_weights(registry) if registry is not None else None
            if published is not None and not _conflicts(host, published):
                plan.actions.append(
                    f"re-pull {ref}: pth/ has {len(missing)} weight(s) the local image lacks"
                )
                index = published
                missing = sorted(set(host) - set(index))
    needed_missing = _required_missing(required, index) if index is not None else []
    plan.will_build = rebuild or index is None or bool(missing) or bool(needed_missing)
    if not plan.will_build:
        if local is not None and not is_published(image_ref(), local):
            plan.actions.append("retry docker push (the registry does not hold the local image)")
        return plan
    reason = (
        "--rebuild-docker" if rebuild
        else "the tag is absent in the registry" if index is None
        else f"{len(missing)} weight(s) in pth/ are missing from the image" if missing
        else f"the run needs {len(needed_missing)} manifest checkpoint(s) the image lacks: "
             + ", ".join(needed_missing)
    )
    if not build:
        plan.error = f"--no-docker-build is set, but a build is needed: {reason}"
        return plan
    plan.actions.append(f"build needed: {reason}")
    absent = sorted(set(manifest_checkpoints()) - set(host))
    if absent:
        source = ref if local is not None else latest_ref()
        plan.actions.append(f"recover from {source} (docker create, cp, rm): {', '.join(absent)}")
        plan.actions.append("download what recovery cannot supply (download_files.py)")
    if not uses_containerd_store():
        plan.error = CLASSIC_STORE_HELP
        return plan
    plan.actions += [
        f"build base {base_ref()} (docker buildx build)",
        f"build the weights stack as {ref} and {latest_ref()}",
        "docker push both tags",
    ]
    return plan


# ---------------------------------------------------------------------------
# Pull, recover, build, publish
# ---------------------------------------------------------------------------


def _pull(ref: str) -> bool:
    print(f"pulling {ref} ...")
    result = _docker(["pull", ref], stream=True)
    if result.returncode != 0:
        print(f"note: could not pull {ref}")
    return result.returncode == 0


def _recovery_source() -> str | None:
    """Image to copy missing weights from: the local df tag, else latest (pulled if needed)."""
    for candidate in (image_ref(), latest_ref()):
        if _inspect_local(candidate) is not None:
            return candidate
    return latest_ref() if _pull(latest_ref()) else None


def recover_from_image(missing: list[str], source: str) -> list[str]:
    """Copy ``missing`` checkpoints out of ``source`` into PTH_DIR; return those recovered."""
    created = _docker(["create", source])
    container = created.stdout.strip()
    if created.returncode != 0 or not container:
        print(f"warning: could not create a container from {source}:\n{_tail(created, 5)}")
        return []
    recovered: list[str] = []
    models.PTH_DIR.mkdir(parents=True, exist_ok=True)
    try:
        for name in missing:
            target = models.PTH_DIR / name
            result = _docker(["cp", f"{container}:{CONTAINER_PTH}/{name}", str(target)])
            if result.returncode != 0 or not target.is_file():
                print(f"note: {name} is not in {source}")
                continue
            if not _hash_matches_name(name, _sha256_file(target)):
                print(f"warning: {name} from {source} fails its hash-prefix check; discarded")
                target.unlink(missing_ok=True)
                continue
            print(f"recovered {name} from {source}")
            recovered.append(name)
    finally:
        _docker(["rm", container])
    return recovered


def download_missing() -> bool:
    """Run download_files.py in its default mode. It skips files that already exist."""
    print("downloading the checkpoints still missing ...")
    process = subprocess.Popen(
        [sys.executable, str(DOWNLOADER)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace",
    )
    assert process.stdout is not None
    for line in process.stdout:
        _echo(line)
    return process.wait() == 0


def render_weights_dockerfile(weights: Mapping[str, str], base: str, dockerfile_sha: str) -> str:
    """The generated weights Dockerfile: one sorted, reproducible COPY per manifest file."""
    lines = [
        "# syntax=docker/dockerfile:1.7",
        "# Generated by exporter/docker_runner.py. Do not edit.",
        f"FROM {base}",
    ]
    for name in sorted(weights):
        lines.append(
            f"COPY --link --chmod=0644 mmdeploy-convert/pth/{name} {CONTAINER_PTH}/{name}"
        )
    index = json.dumps({name: weights[name] for name in sorted(weights)}, separators=(",", ":"))
    lines.append(
        f"LABEL {DOCKERFILE_LABEL}={json.dumps(dockerfile_sha)} {WEIGHTS_LABEL}={json.dumps(index)}"
    )
    return "\n".join(lines) + "\n"


def base_build_command() -> list[str]:
    """Arguments after ``docker`` for the base stage."""
    return [
        "buildx", "build",
        "--provenance=false", "--sbom=false",
        "-f", str(DOCKERFILE),
        "--output", f"type=image,name={base_ref()},rewrite-timestamp=true",
        str(models.REPO_ROOT),
    ]


def weights_build_command(dockerfile: Path) -> list[str]:
    """Arguments after ``docker`` for the weights stage (two names, so the value is CSV-quoted)."""
    names = f"{image_ref()},{latest_ref()}"
    return [
        "buildx", "build",
        "--provenance=false", "--sbom=false",
        "-f", str(dockerfile),
        "--output", f'type=image,"name={names}",rewrite-timestamp=true',
        str(models.REPO_ROOT),
    ]


def build_image(weights: Mapping[str, str]) -> None:
    """Build the base, then the weights stack, tagged image_ref() and latest."""
    if not uses_containerd_store():
        raise RuntimeError(CLASSIC_STORE_HELP)
    env = {"SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH}
    print(f"building base image {base_ref()} ...")
    if _docker(base_build_command(), env=env, stream=True).returncode != 0:
        raise RuntimeError(f"docker build failed for {base_ref()}")
    build_dir = docker_build_dir()
    build_dir.mkdir(parents=True, exist_ok=True)
    dockerfile = build_dir / "Dockerfile.weights"
    dockerfile.write_text(
        render_weights_dockerfile(weights, base_ref(), dockerfile_sha256()),
        encoding="utf-8", newline="\n",
    )
    print(f"building {image_ref()} with {len(weights)} weight layer(s) ...")
    if _docker(weights_build_command(dockerfile), env=env, stream=True).returncode != 0:
        raise RuntimeError(f"docker build failed for {image_ref()}")


def layers_log_path() -> Path:
    return docker_build_dir() / "layers.json"


def record_layers(weights: Mapping[str, str]) -> None:
    """Log {file sha256: layer digest}; warn when a known file's layer digest changed."""
    layers = ((_inspect_local(image_ref()) or {}).get("RootFS") or {}).get("Layers") or []
    names = sorted(weights)
    if len(layers) < len(names):
        print("warning: could not map the weight layers (fewer image layers than weights)")
        return
    current = {
        weights[name]: digest for name, digest in zip(names, layers[len(layers) - len(names):])
    }
    path = layers_log_path()
    previous: dict[str, str] = {}
    try:
        previous = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    for sha, digest in current.items():
        if sha in previous and previous[sha] != digest:
            print(
                f"warning: layer digest changed for file sha256 {sha[:12]}: "
                f"{previous[sha][:19]} -> {digest[:19]} (lost build determinism; the push "
                f"uploads this layer again)"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**previous, **current}, indent=2, sort_keys=True), encoding="utf-8")


def publish() -> bool:
    """docker push both tags. A failure warns and returns False; the local image stays usable."""
    ok = True
    # `latest` always points at the image being published, never at an older local copy.
    _docker(["tag", image_ref(), latest_ref()])
    for ref in (image_ref(), latest_ref()):
        print(f"pushing {ref} ...")
        if _docker(["push", ref], stream=True).returncode != 0:
            ok = False
            print(
                f"warning: could not push {ref} (not logged in, no rights, or offline). "
                f"Continuing with the local image; the next run retries the push."
            )
    return ok


def _rebuild(host: dict[str, str], old_index: Mapping[str, str] | None) -> dict[str, str]:
    """Recover and download missing weights, build, record layers. Returns the baked index."""
    if not uses_containerd_store():
        raise RuntimeError(CLASSIC_STORE_HELP)
    manifest = manifest_checkpoints()
    missing = sorted(set(manifest) - set(host))
    if missing:
        source = _recovery_source()
        if source is not None:
            recover_from_image(missing, source)
            if old_index is None:
                old_index = _label_weights(_labels(_inspect_local(source))) or {}
        host = host_weights_index()
        missing = sorted(set(manifest) - set(host))
    if missing:
        download_missing()
        host = host_weights_index()
        missing = sorted(set(manifest) - set(host))
    if missing:
        raise RuntimeError(
            f"cannot build {image_ref()}: {len(missing)} manifest weight(s) are in neither the "
            "existing image nor the download source, and a build would drop them:\n"
            + "\n".join(f"    {name}" for name in missing)
        )
    dropped = sorted(set(old_index or {}) - set(manifest))
    if dropped:
        print(f"note: {len(dropped)} weight(s) of the old image are not in the manifest and are dropped:")
        for name in dropped:
            print(f"    {name}")
    build_image(host)
    record_layers(host)
    return host


_verified: WeightsSource | None = None


def reset_verification() -> None:
    """Forget the cached result (for tests)."""
    global _verified
    _verified = None


def ensure_image(build: bool = True, *, rebuild: bool = False, required: Iterable[str] = ()) -> WeightsSource:
    """Make the image for this checkout available locally and return its weights (plan section 6).

    ``build=False`` (``--no-docker-build``) still pulls, but stops where a build would be needed.
    ``rebuild=True`` (``--rebuild-docker``) always rebuilds and publishes.
    ``required`` names the checkpoints that the run needs. One that is in the manifest but not in
    the image label starts the rebuild (recover, download, build, publish), even when pth/ lacks it
    too (D29).
    """
    global _verified
    required = list(required)
    if _verified is not None and not rebuild and not _required_missing(required, _verified.index):
        return _verified

    ref = image_ref()
    host = host_weights_index()
    local = _inspect_local(ref)
    pulled = False
    if local is None and _pull(ref):
        pulled = True
        local = _inspect_local(ref)
    index = image_weights_index(ref) if local is not None else None

    missing: list[str] = sorted(host)
    if index is not None:
        conflicts = _conflicts(host, index)
        if conflicts:
            raise RuntimeError(_conflict_error(conflicts))
        missing = sorted(set(host) - set(index))
        if missing and not pulled and _pull(ref):
            # Another machine may have published the missing weights.
            local = _inspect_local(ref)
            index = image_weights_index(ref)
            conflicts = _conflicts(host, index)
            if conflicts:
                raise RuntimeError(_conflict_error(conflicts))
            missing = sorted(set(host) - set(index))

    needed_missing = _required_missing(required, index) if index is not None else []
    if rebuild or index is None or missing or needed_missing:
        reason = (
            "--rebuild-docker" if rebuild
            else f"{ref} is not in the registry" if index is None
            else f"{len(missing)} weight(s) in {models.PTH_DIR} are not in the image" if missing
            else f"the run needs {len(needed_missing)} checkpoint(s) the image lacks: "
                 + ", ".join(needed_missing)
        )
        if not build:
            raise RuntimeError(f"a docker build is needed ({reason}) but --no-docker-build is set")
        print(f"building {ref}: {reason}")
        index = _rebuild(host, index)
        publish()
    elif not is_published(ref, local):
        print(f"the registry does not hold the local {ref}; retrying the push")
        publish()

    _verified = WeightsSource((_inspect_local(ref) or {}).get("Id"), index, dict(host), True)
    return _verified


def container_weights_path(
    filename: str, weights_source: WeightsSource | None = None
) -> str:
    """Container path of a baked weight, refusing names the image does not hold.

    This is the only path a worker should be handed: reading weights from the
    bind-mounted checkout would reintroduce a second source. If the name is not
    baked in, say so instead of falling back.
    """
    if weights_source is not None and filename not in weights_source.index:
        raise RuntimeError(
            f"weights {filename!r} are not baked into the {image_ref()} image. "
            f"Add it to the download_files.py manifest and rebuild (--rebuild-docker)."
        )
    return f"{CONTAINER_PTH}/{filename}"


def host_to_container(path: Path) -> str:
    """Map a repo-root-anchored host path to its /repo container path."""
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(models.REPO_ROOT)
    except ValueError as exc:
        raise ValueError(f"path is outside the repository: {resolved}") from exc
    return f"{CONTAINER_REPO}/{relative.as_posix()}"


def worker_path(path: Path) -> str:
    """Path to hand to a worker: /repo mapping when repo-anchored, else the raw absolute path.

    Dev exports roots outside the repository are the caller's responsibility to
    make visible inside the container (e.g. with an extra bind mount).
    """
    try:
        return host_to_container(path)
    except ValueError:
        print(f"warning: {path} is outside the repo; passing the host path to the worker")
        return str(Path(path).resolve())


def run_worker(
    script: str,
    args: list[str],
    *,
    coco_cache: Path | None = None,
    gpus: bool = True,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run exporter/worker/<script> in the exporter container."""
    command = [
        "docker", "run", "--rm",
        "--entrypoint", "python3",
        # Docker's default /dev/shm is 64 MB, which is too small for any
        # accidental dataloader multiprocessing (PyTorch reports it as a
        # "Bus error" in a loader worker).
        "--shm-size", "2g",
        "-v", f"{models.REPO_ROOT}:{CONTAINER_REPO}",
        "-e", "TZ=UTC",
        "-e", "PYTHONUNBUFFERED=1",
    ]
    if coco_cache is not None:
        command.append("-v")
        command.append(f"{Path(coco_cache).resolve()}:{CONTAINER_COCO}:ro")
    if gpus:
        command.append("--gpus")
        command.append("all")
    command.append(image_ref())
    command.append(f"{CONTAINER_REPO}/exporter/worker/{script}")
    command.extend(args)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert process.stdout is not None
    output: list[str] = []
    for line in process.stdout:
        output.append(line)
        print(line, end="", flush=True)
    returncode = process.wait()
    result = subprocess.CompletedProcess(command, returncode, stdout="".join(output), stderr="")
    if check and result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-30:])
        raise RuntimeError(f"worker {script} failed (exit {result.returncode}):\n{tail}")
    return result
