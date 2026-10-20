"""Docker orchestration for in-container exporter workers.

Workers are plain python scripts under exporter/worker/ invoked with the
repository mounted at /repo and (optionally) the COCO val2017 cache mounted
read-only at /repo/coco_cache. The openmmlab-exporter image is a slim mmdeploy image
(see mmdeploy-convert/Dockerfile.exporter) with no ENTRYPOINT.

Model weights are *baked into the image* at /data/pth, because the upstream
checkpoints may not stay downloadable. That makes the image the weights root:
every container process reads them from /data/pth, and the checkout copy under
mmdeploy-convert/pth/ is only a build input. ensure_image() verifies that the
two agree before an export runs, so a stale image cannot quietly mix vintages.

The image is also stamped with the sha256 of the Dockerfile it was built from
(DOCKERFILE_LABEL), so an image built before a Dockerfile change - a newly
pinned package, say - is detected and rebuilt instead of silently used.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from exporter import models

DOCKERFILE = models.MMDEPLOY_DIR / "Dockerfile.exporter"
CONTAINER_REPO = "/repo"
CONTAINER_COCO = "/repo/coco_cache"
CONTAINER_PTH = models.CONTAINER_PTH
DOCKERFILE_LABEL = "openmmlab-exporter.dockerfile-sha256"

# Emits {filename: sha256} for /data/pth as JSON. python3 rather than sha256sum
# because it is the interpreter the worker entrypoint already depends on, and
# because JSON output needs no parsing.
_HASH_PTH_SCRIPT = (
    "import glob,hashlib,json,os,sys;"
    "d=sys.argv[1];"
    "print(json.dumps({os.path.basename(p):hashlib.sha256(open(p,'rb').read()).hexdigest()"
    " for p in sorted(glob.glob(os.path.join(d,'*.pth')))}))"
)


def image_exists() -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", models.DOCKER_IMAGE],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


def build_image() -> None:
    print(f"building docker image {models.DOCKER_IMAGE} ...")
    process = subprocess.Popen(
        [
            "docker", "build",
            "-f", str(DOCKERFILE),
            "-t", models.DOCKER_IMAGE,
            "--label", f"{DOCKERFILE_LABEL}={dockerfile_sha256()}",
            str(models.REPO_ROOT),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="")
    if process.wait() != 0:
        raise RuntimeError(f"docker build failed for {models.DOCKER_IMAGE}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dockerfile_sha256() -> str:
    """sha256 of the checkout's Dockerfile.exporter."""
    return _sha256_file(DOCKERFILE)


def image_dockerfile_sha256() -> str | None:
    """Dockerfile sha256 the image was built from, or None for an unstamped image."""
    result = subprocess.run(
        [
            "docker", "image", "inspect",
            "--format", "{{ index .Config.Labels \"%s\" }}" % DOCKERFILE_LABEL,
            models.DOCKER_IMAGE,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    value = result.stdout.strip()
    return value if value and value != "<no value>" else None


def _stale_reason() -> str | None:
    """Why the image no longer matches the checkout's Dockerfile, or None if it does."""
    built_from = image_dockerfile_sha256()
    if built_from is None:
        return f"the {models.DOCKER_IMAGE} image predates Dockerfile stamping"
    if built_from != dockerfile_sha256():
        return f"{DOCKERFILE.name} has changed since the {models.DOCKER_IMAGE} image was built"
    return None


def _stale_error(reason: str, cannot_rebuild_because: str) -> str:
    return "\n".join([
        f"error: {reason}, and {cannot_rebuild_because}.",
        "",
        "  A stale image can be missing packages the configs now need.",
        "",
        "    rebuild              --rebuild-image",
        "    run on it anyway     --use-image-weights",
    ])


@dataclass(frozen=True)
class WeightsSource:
    """The weights a container will read, and how they were verified.

    ``index`` is what is baked into the image — authoritative, because that is
    what workers actually open. ``host_index`` is the checkout copy, kept so
    drift can be reported and a missing image entry can be detected.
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

    @property
    def rebuild_is_safe(self) -> bool:
        """True when rebuilding the image cannot lose any weight.

        Only additions are safe. Anything the image holds that the checkout does
        not — a name the checkout lacks, or different bytes under a shared name —
        would be dropped or overwritten, and the image is its only copy.
        """
        return not self.only_in_image and not self.changed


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


def image_id() -> str | None:
    """Image ID (``sha256:...``), or None when the image is absent."""
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", models.DOCKER_IMAGE],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return result.stdout.strip() or None


def image_weights_index() -> dict[str, str]:
    """sha256 of every .pth baked into the image at CONTAINER_PTH, keyed by name."""
    result = subprocess.run(
        [
            "docker", "run", "--rm",
            "--entrypoint", "python3",
            models.DOCKER_IMAGE,
            "-c", _HASH_PTH_SCRIPT,
            CONTAINER_PTH,
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        tail = "\n".join((result.stdout + result.stderr).splitlines()[-20:])
        raise RuntimeError(f"could not read the weights baked at {CONTAINER_PTH}:\n{tail}")
    return json.loads(result.stdout.strip() or "{}")


def host_weights_index() -> dict[str, str]:
    """sha256 of every .pth in the checkout's models.PTH_DIR, keyed by name."""
    return {path.name: _sha256_file(path) for path in sorted(models.PTH_DIR.glob("*.pth"))}


def _host_weights_present() -> bool:
    return models.PTH_DIR.is_dir() and any(models.PTH_DIR.glob("*.pth"))


def _drift_error(drift: WeightsDrift) -> str:
    lines = [
        f"error: the {models.DOCKER_IMAGE} image and {models.PTH_DIR} disagree about weights.",
        "",
    ]
    if drift.only_in_image:
        lines.append(
            f"  baked into the image only ({len(drift.only_in_image)}): "
            f"a rebuild would drop them"
        )
        lines += [f"    {name}" for name in sorted(drift.only_in_image)[:5]]
    if drift.changed:
        lines.append(
            f"  differ between image and checkout ({len(drift.changed)}): "
            f"a rebuild would replace the baked bytes"
        )
        lines += [f"    {name}" for name in sorted(drift.changed)[:5]]
    if drift.only_in_host:
        lines.append(
            f"  in the checkout only ({len(drift.only_in_host)}): safe to add"
        )
    lines += [
        "",
        "  Rebuilding is not automatic because the image holds weights the checkout",
        "  does not, and the image is their only copy.",
        "",
        "    rebuild anyway       --rebuild-image --force",
        "    use the baked ones   --use-image-weights",
        "    refetch checkpoints  python mmdeploy-convert/download_files.py",
    ]
    return "\n".join(lines)


_verified: WeightsSource | None = None


def reset_verification() -> None:
    """Forget the cached verification (for tests, or after mutating the checkout)."""
    global _verified
    _verified = None


def ensure_image(
    build: bool = True,
    *,
    rebuild: bool = False,
    force: bool = False,
    use_image_weights: bool = False,
) -> WeightsSource:
    """Ensure the image exists and its baked weights agree with the checkout.

    Auto-rebuilds when the checkout holds weights the image lacks, or when the
    Dockerfile changed since the image was built, since neither rebuild can lose
    anything. Refuses to rebuild when the image holds weights the checkout does
    not (the image would be their only copy) unless ``force`` is set — pass
    ``use_image_weights`` to skip the comparison and use the image as-is.
    ``build=False`` refuses a stale-Dockerfile rebuild instead of running it.
    """
    global _verified
    if _verified is not None and not rebuild and not force:
        return _verified

    if not image_exists():
        if not build:
            raise RuntimeError(
                f"docker image {models.DOCKER_IMAGE} not found; build it first "
                f"(docker build -f {DOCKERFILE} -t {models.DOCKER_IMAGE} {models.REPO_ROOT})"
            )
        build_image()

    image_index = image_weights_index()
    current_id = image_id()
    stale = _stale_reason()

    if use_image_weights:
        if stale:
            print(f"warning: {stale}; using it as-is (--use-image-weights)")
        _verified = WeightsSource(current_id, image_index, {}, False)
        return _verified

    if not _host_weights_present():
        if not image_index:
            raise RuntimeError(
                f"no model weights found: {models.PTH_DIR} has none and the "
                f"{models.DOCKER_IMAGE} image bakes none either.\n"
                "    download them   python mmdeploy-convert/download_files.py\n"
                "    then rebuild    --rebuild-image"
            )
        if stale:
            raise RuntimeError(_stale_error(
                stale, f"{models.PTH_DIR} is empty, so a rebuild would drop every baked weight"
            ))
        print(
            f"note: no weights in {models.PTH_DIR}; using the {len(image_index)} "
            f"baked into the {models.DOCKER_IMAGE} image"
        )
        _verified = WeightsSource(current_id, image_index, {}, False)
        return _verified

    host_index = host_weights_index()
    drift = weights_drift(host_index, image_index)

    if drift.is_clean and not stale and not rebuild and not force:
        _verified = WeightsSource(current_id, image_index, host_index, True)
        return _verified

    if not drift.is_clean and not drift.rebuild_is_safe and not force:
        raise RuntimeError(_drift_error(drift))

    if stale and not build and not rebuild and not force:
        raise RuntimeError(_stale_error(stale, "building is disabled (--no-build)"))

    if drift.is_clean and stale and not rebuild and not force:
        print(f"{stale}; rebuilding ...")
    elif drift.is_clean:
        print(f"rebuilding {models.DOCKER_IMAGE} (--rebuild-image) ...")
    elif drift.rebuild_is_safe:
        print(
            f"{len(drift.only_in_host)} weight(s) in {models.PTH_DIR} are not baked into "
            f"{models.DOCKER_IMAGE}; rebuilding ..."
        )
    else:
        print(
            f"rebuilding {models.DOCKER_IMAGE} with --force; "
            f"{len(drift.only_in_image) + len(drift.changed)} baked weight(s) will be "
            f"replaced or dropped"
        )
    build_image()

    image_index = image_weights_index()
    current_id = image_id()
    _verified = WeightsSource(current_id, image_index, host_weights_index(), True)
    return _verified


def container_weights_path(
    filename: str, weights_source: WeightsSource | None = None
) -> str:
    """Container path of a baked weight, refusing names the image does not hold.

    This is the only path a worker should be handed: reading weights from the
    bind-mounted checkout would reintroduce the second source that baking is
    meant to remove. If the name is not baked in, say so instead of falling back.
    """
    if weights_source is not None and filename not in weights_source.index:
        raise RuntimeError(
            f"weights {filename!r} are not baked into the {models.DOCKER_IMAGE} image. "
            f"Restore {models.PTH_DIR / filename} and rebuild (--rebuild-image)."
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
    command.append(models.DOCKER_IMAGE)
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
