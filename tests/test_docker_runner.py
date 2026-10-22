from io import StringIO
import hashlib
import json
import re
import shlex
import subprocess
from pathlib import Path

import pytest

from exporter import docker_runner, models


def test_host_to_container_maps_repo_paths(tmp_path):
    inside = models.REPO_ROOT / "exports" / "a.onnx"
    assert docker_runner.host_to_container(inside) == "/repo/exports/a.onnx"
    with pytest.raises(ValueError):
        docker_runner.host_to_container(tmp_path / "outside.onnx")


def test_run_worker_argv(monkeypatch, capsys):
    captured = {}

    class FakeProcess:
        def __init__(self, command, **kwargs):
            captured["command"] = command
            captured["kwargs"] = kwargs
            self.stdout = StringIO("worker output\n")

        def wait(self):
            assert self.stdout.tell() == len("worker output\n")
            return 0

    def fake_popen(command, **kwargs):
        return FakeProcess(command, **kwargs)

    monkeypatch.setattr(docker_runner.subprocess, "Popen", fake_popen)
    result = docker_runner.run_worker(
        "eval_pth.py",
        ["--model-cfg", "/repo/mmdeploy-convert/model_cfgs/x.py", "--batch", "2"],
        coco_cache=Path("C:/cache"),
    )
    command = captured["command"]
    assert command[:4] == ["docker", "run", "--rm", "--entrypoint"]
    assert "python3" in command
    assert command[command.index(docker_runner.image_ref()) + 1] == "/repo/exporter/worker/eval_pth.py"
    assert "--gpus" in command
    assert "-e" in command
    assert "PYTHONUNBUFFERED=1" in command
    assert command[command.index("--shm-size") + 1] == "2g"
    assert captured["kwargs"]["stdout"] == subprocess.PIPE
    assert captured["kwargs"]["stderr"] == subprocess.STDOUT
    coco_mount = next(a for a in command if "coco_cache:ro" in a)
    assert coco_mount.endswith(":/repo/coco_cache:ro")
    assert "-v" in command
    assert result.stdout == "worker output\n"
    assert capsys.readouterr().out == "worker output\n"


def test_run_worker_check_raises(monkeypatch):
    class FakeProcess:
        def __init__(self, command, **kwargs):
            self.stdout = StringIO("boom\n")

        def wait(self):
            return 3

    monkeypatch.setattr(docker_runner.subprocess, "Popen", FakeProcess)
    with pytest.raises(RuntimeError, match="boom"):
        docker_runner.run_worker("eval_pth.py", [])



def test_weights_drift_classifies_each_direction():
    drift = docker_runner.weights_drift(
        {"same.pth": "h", "added.pth": "h", "edited.pth": "new"},
        {"same.pth": "h", "gone.pth": "i", "edited.pth": "old"},
    )
    assert drift.only_in_host == {"added.pth"}
    assert drift.only_in_image == {"gone.pth"}
    assert drift.changed == {"edited.pth"}
    assert not drift.is_clean


def test_weights_drift_clean_and_additive():
    clean = docker_runner.weights_drift({"a.pth": "h"}, {"a.pth": "h"})
    assert clean.is_clean
    additive = docker_runner.weights_drift({"a.pth": "h", "b.pth": "h"}, {"a.pth": "h"})
    assert not additive.only_in_image and not additive.changed


def test_container_weights_path_points_at_the_baked_copy():
    assert docker_runner.container_weights_path("a.pth") == "/data/pth/a.pth"


def test_container_weights_path_rejects_unbaked_weight():
    source = docker_runner.WeightsSource("sha256:x", {"a.pth": "h"}, {}, True)
    assert docker_runner.container_weights_path("a.pth", source) == "/data/pth/a.pth"
    with pytest.raises(RuntimeError, match="not baked into"):
        docker_runner.container_weights_path("missing.pth", source)


def test_container_weights_path_treats_empty_index_as_missing_weights():
    """An empty index is knowledge (the image bakes nothing), not ignorance."""
    source = docker_runner.WeightsSource("sha256:x", {}, {}, False)
    with pytest.raises(RuntimeError, match="not baked into"):
        docker_runner.container_weights_path("a.pth", source)




# ---------------------------------------------------------------------------
# Published image workflow (plan section 6). A fake `docker` replaces
# docker_runner._docker; no test touches real Docker.
# ---------------------------------------------------------------------------

DF_SHA = "ab" * 32
READ_ONLY = {"image inspect", "buildx imagetools", "info"}


def _named(stem: str, content: bytes) -> tuple[str, bytes]:
    """A checkpoint name that carries the sha256 prefix of its content (as OpenMMLab names do)."""
    salt = 0
    while True:
        data = content + str(salt).encode()
        prefix = hashlib.sha256(data).hexdigest()[:8]
        if any(c in "abcdef" for c in prefix):
            return f"{stem}-{prefix}.pth", data
        salt += 1


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class FakeDocker:
    def __init__(self, pth: Path):
        self.pth = pth
        self.local: dict[str, dict] = {}
        self.image_files: dict[str, dict[str, bytes]] = {}
        self.registry: dict[str, dict] = {}  # ref -> {"labels", "files"}
        self.containerd = True
        self.push_ok = True
        self.layer_salt = ""
        self.calls: list[tuple[list[str], dict]] = []
        self.cids: dict[str, str] = {}

    # -- helpers for tests
    def add_local(self, ref, files: dict[str, bytes], *, digest=True, labels=True):
        """A local image. Like the containerd store, RepoDigests always holds the local manifest
        digest. ``digest=True`` means the registry also holds this exact image (published)."""
        index = {n: _sha(b) for n, b in files.items()}
        cfg_labels = {docker_runner.WEIGHTS_LABEL: json.dumps(index)} if labels else {}
        manifest = "sha256:" + "d" * 64
        self.local[ref] = {
            "Id": manifest,
            "Config": {"Labels": cfg_labels},
            "RepoDigests": [f"{models.DOCKER_REPOSITORY}@{manifest}"],
            "RootFS": {"Layers": [f"sha256:base{i}" for i in range(2)]},
        }
        self.image_files[ref] = dict(files)
        if digest and ref not in self.registry:
            self.registry[ref] = {
                "labels": cfg_labels, "files": dict(files), "digest": manifest, "local_only": True,
            }

    def add_registry(self, ref, files: dict[str, bytes]):
        index = {n: _sha(b) for n, b in files.items()}
        self.registry[ref] = {
            "labels": {docker_runner.WEIGHTS_LABEL: json.dumps(index)}, "files": dict(files),
            "digest": "sha256:" + "f" * 64,
        }

    def names(self):
        return [" ".join(args[:2]) for args, _ in self.calls]

    def count(self, prefix: str) -> int:
        return sum(1 for n in self.names() if n.startswith(prefix))

    def builds(self):
        return [(a, e) for a, e in self.calls if a[:2] == ["buildx", "build"]]

    def mutating(self):
        return [n for n in self.names() if not any(n.startswith(r) for r in READ_ONLY)]

    # -- the fake
    def __call__(self, args, *, env=None, stream=False):
        self.calls.append((list(args), dict(env or {})))

        def cp(rc=0, out=""):
            return subprocess.CompletedProcess(["docker", *args], rc, out, "")

        if args[:2] == ["image", "inspect"]:
            image = self.local.get(args[2])
            return cp(0, json.dumps([image])) if image else cp(1)
        if args[:3] == ["buildx", "imagetools", "inspect"]:
            entry = self.registry.get(args[3])
            if not entry:
                return cp(1)
            if "{{json .Manifest}}" in args:
                return cp(0, json.dumps({"digest": entry["digest"], "size": 1}))
            return cp(0, json.dumps(entry["labels"]))
        if args[0] == "info":
            driver = docker_runner.CONTAINERD_SNAPSHOTTER if self.containerd else "overlay2"
            return cp(0, json.dumps([["driver-type", driver]]))
        if args[0] == "pull":
            entry = self.registry.get(args[1])
            if not entry:
                return cp(1)
            self.add_local(args[1], {}, digest=False)
            self.local[args[1]]["Config"]["Labels"] = entry["labels"]
            self.local[args[1]]["Id"] = entry["digest"]
            self.local[args[1]]["RepoDigests"] = [f"{models.DOCKER_REPOSITORY}@{entry['digest']}"]
            self.image_files[args[1]] = dict(entry["files"])
            return cp()
        if args[0] == "create":
            if args[1] not in self.local:
                return cp(1)
            self.cids["cid1"] = args[1]
            return cp(0, "cid1\n")
        if args[0] == "cp":
            container, _, path = args[1].partition(":")
            name = path.rsplit("/", 1)[-1]
            files = self.image_files[self.cids[container]]
            if name not in files:
                return cp(1)
            Path(args[2]).write_bytes(files[name])
            return cp()
        if args[0] == "rm":
            return cp()
        if args[0] == "tag":
            self.local[args[2]] = self.local[args[1]]
            self.image_files[args[2]] = self.image_files[args[1]]
            return cp()
        if args[:2] == ["buildx", "build"]:
            return self._build(args, cp)
        if args[0] == "push":
            if not self.push_ok:
                return cp(1)
            image = self.local[args[1]]
            self.registry[args[1]] = {
                "labels": image["Config"]["Labels"], "files": dict(self.image_files[args[1]]),
                "digest": image["Id"],
            }
            return cp()
        if args[0] == "run":
            files = self.image_files[args[args.index("-c") - 1]]
            return cp(0, json.dumps({n: _sha(b) for n, b in files.items()}))
        raise AssertionError(f"unexpected docker call: {args}")

    def _build(self, args, cp):
        dockerfile = Path(args[args.index("-f") + 1])
        output = args[args.index("--output") + 1]
        if dockerfile.name != "Dockerfile.weights":
            self.local[docker_runner.base_ref()] = {
                "Id": "sha256:b", "Config": {"Labels": {}}, "RepoDigests": [],
                "RootFS": {"Layers": ["sha256:base0", "sha256:base1"]},
            }
            return cp()
        text = dockerfile.read_text(encoding="utf-8")
        names = re.findall(r"^COPY --link --chmod=0644 mmdeploy-convert/pth/(\S+) ", text, re.M)
        label_line = next(l for l in text.splitlines() if l.startswith("LABEL "))
        labels = dict(tok.split("=", 1) for tok in shlex.split(label_line[len("LABEL "):]))
        layers = ["sha256:base0", "sha256:base1"] + [
            "sha256:" + _sha(self.pth.joinpath(n).read_bytes() + self.layer_salt.encode())
            for n in names
        ]
        files = {n: self.pth.joinpath(n).read_bytes() for n in names}
        for ref in re.search(r'"name=([^"]+)"', output).group(1).split(","):
            # The containerd store records the manifest digest of a local build in RepoDigests,
            # although nothing was pushed (seen on the first real build, 2026-10-21).
            manifest = "sha256:" + "2" * 64
            self.local[ref] = {
                "Id": manifest, "Config": {"Labels": labels},
                "RepoDigests": [f"{models.DOCKER_REPOSITORY}@{manifest}"], "RootFS": {"Layers": layers},
            }
            self.image_files[ref] = files
        return cp()


@pytest.fixture(autouse=True)
def _reset_verification():
    docker_runner.reset_verification()
    yield
    docker_runner.reset_verification()


class Env:
    def __init__(self, tmp_path, monkeypatch):
        self.pth = tmp_path / "pth"
        self.pth.mkdir()
        self.fake = FakeDocker(self.pth)
        self.downloads: list[str] = []
        self.downloadable: dict[str, bytes] = {}
        self.files = dict([_named("alpha", b"A"), _named("beta", b"B"), _named("gamma", b"C")])
        self.manifest = {name: "https://example.invalid/" + name for name in self.files}
        monkeypatch.setattr(models, "PTH_DIR", self.pth)
        monkeypatch.setattr(models, "BUILD_ROOT", tmp_path / "build")
        monkeypatch.setattr(docker_runner, "dockerfile_sha256", lambda: DF_SHA)
        monkeypatch.setattr(docker_runner, "_docker", self.fake)
        monkeypatch.setattr(docker_runner, "manifest_checkpoints", lambda: dict(self.manifest))
        monkeypatch.setattr(docker_runner, "download_missing", self._download)
        self.ref = docker_runner.image_ref()
        self.latest = docker_runner.latest_ref()

    def _download(self):
        self.downloads.append("download")
        for name, data in self.downloadable.items():
            target = self.pth / name
            if not target.exists():
                target.write_bytes(data)
        return True

    def put(self, *names):
        for name in names:
            (self.pth / name).write_bytes(self.files[name])

    def image_files(self, *names):
        return {n: self.files[n] for n in names}

    @property
    def all(self):
        return sorted(self.files)


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def _weights_dockerfile() -> str:
    return (models.BUILD_ROOT / "docker" / "Dockerfile.weights").read_text(encoding="utf-8")


def test_image_ref_uses_repository_and_dockerfile_prefix(env):
    assert env.ref == f"domscott/openmmlab-exporter:df-{DF_SHA[:12]}"
    assert env.latest == "domscott/openmmlab-exporter:latest"
    assert not hasattr(models, "DOCKER_IMAGE")


def test_image_tag_ignores_pth_changes(env):
    before = docker_runner.image_ref()
    env.put(*env.all)
    (env.pth / "another.pth").write_bytes(b"x")
    assert docker_runner.image_ref() == before


def test_image_tag_follows_the_real_dockerfile(monkeypatch):
    monkeypatch.undo()
    expected = hashlib.sha256(docker_runner.DOCKERFILE.read_bytes()).hexdigest()[:12]
    assert docker_runner.image_ref().endswith(f":df-{expected}")


def test_local_hit_does_nothing(env):
    env.put(*env.all)
    env.fake.add_local(env.ref, env.image_files(*env.all))
    source = docker_runner.ensure_image()
    assert env.fake.count("pull") == 0 and env.fake.count("buildx build") == 0
    assert env.fake.count("push") == 0
    assert set(source.index) == set(env.all)


def test_pull_hit_uses_registry_image(env):
    env.put(*env.all)
    env.fake.add_registry(env.ref, env.image_files(*env.all))
    docker_runner.ensure_image()
    assert env.fake.count("pull") == 1 and env.fake.count("buildx build") == 0


def test_pull_only_works_on_the_classic_store(env):
    env.fake.containerd = False
    env.fake.add_registry(env.ref, env.image_files(*env.all))
    docker_runner.ensure_image()
    assert env.fake.count("pull") == 1


def test_registry_miss_builds_and_publishes(env):
    env.put(*env.all)
    source = docker_runner.ensure_image()
    assert set(source.index) == set(env.all)
    base, weights = env.fake.builds()
    assert base[1] == {"SOURCE_DATE_EPOCH": "0"} and weights[1] == {"SOURCE_DATE_EPOCH": "0"}
    for args, _ in (base, weights):
        assert "rewrite-timestamp=true" in args[args.index("--output") + 1]
    assert f"name={docker_runner.base_ref()}," in base[0][base[0].index("--output") + 1]
    output = weights[0][weights[0].index("--output") + 1]
    assert output == f'type=image,"name={env.ref},{env.latest}",rewrite-timestamp=true'
    pushes = [a for a, _ in env.fake.calls if a[0] == "push"]
    assert pushes == [["push", env.ref], ["push", env.latest]]
    record = docker_runner.image_record()
    assert record["published"] is True and record["digest"] == "sha256:" + "2" * 64
    assert record["tag"] == f"df-{DF_SHA[:12]}" and record["image"] == "domscott/openmmlab-exporter"
    assert record["dockerfile_sha256"] == DF_SHA
    assert record["weights"] == {n: _sha(env.files[n]) for n in env.all}


def test_generated_dockerfile_has_one_sorted_copy_per_manifest_file(env):
    env.put(*reversed(env.all))
    docker_runner.ensure_image()
    text = _weights_dockerfile()
    copies = [l for l in text.splitlines() if l.startswith("COPY")]
    assert copies == [
        f"COPY --link --chmod=0644 mmdeploy-convert/pth/{n} /data/pth/{n}" for n in env.all
    ]
    assert text.startswith("# syntax=docker/dockerfile:1.7")
    assert f"FROM {docker_runner.base_ref()}" in text
    assert docker_runner.DOCKERFILE_LABEL in text and docker_runner.WEIGHTS_LABEL in text


def test_real_dockerfile_exporter_has_no_weights_copy():
    text = docker_runner.DOCKERFILE.read_text(encoding="utf-8")
    assert text.startswith("# syntax=docker/dockerfile:1.")
    assert not any(l.startswith("COPY") for l in text.splitlines())


def test_extra_files_are_ignored_and_never_baked(env, capsys):
    env.put(*env.all)
    (env.pth / "extra.pth").write_bytes(b"extra")
    wrong = "wrong-deadbeef.pth"
    env.manifest[wrong] = "https://example.invalid/wrong"
    (env.pth / wrong).write_bytes(b"not matching its name")
    env.fake.add_local(env.ref, env.image_files(*env.all))
    docker_runner.ensure_image()
    out = capsys.readouterr().out
    assert "extra.pth" in out and wrong in out  # warned
    assert env.fake.count("buildx build") == 0  # and no rebuild
    docker_runner.reset_verification()
    env.downloadable = {}
    with pytest.raises(RuntimeError):  # the manifest file with wrong bytes counts as missing
        docker_runner.ensure_image(rebuild=True)
    del env.manifest[wrong]
    docker_runner.ensure_image(rebuild=True)
    assert "extra.pth" not in _weights_dockerfile() and wrong not in _weights_dockerfile()


def test_manifest_weight_missing_from_image_repulls_first(env):
    env.put(*env.all)
    env.fake.add_local(env.ref, env.image_files(*env.all[:2]))
    env.fake.add_registry(env.ref, env.image_files(*env.all))
    source = docker_runner.ensure_image()
    assert env.fake.count("pull") == 1 and env.fake.count("buildx build") == 0
    assert set(source.index) == set(env.all)


def test_manifest_weight_missing_from_image_rebuilds_after_repull(env):
    env.put(*env.all)
    older = env.image_files(*env.all[:2])
    env.fake.add_local(env.ref, older)
    env.fake.add_registry(env.ref, older)
    docker_runner.ensure_image()
    assert env.fake.count("pull") == 1
    assert len(env.fake.builds()) == 2 and env.fake.count("push") == 2


def test_same_name_different_bytes_stops(env):
    env.put(*env.all)
    changed = env.image_files(*env.all)
    changed[env.all[0]] = b"other bytes"
    env.fake.add_local(env.ref, changed)
    with pytest.raises(RuntimeError, match="different bytes"):
        docker_runner.ensure_image()
    assert env.fake.count("buildx build") == 0


def test_weights_recovered_from_the_image_before_download(env):
    env.fake.add_local(env.ref, env.image_files(*env.all[:2]))
    env.put(env.all[0], env.all[2])  # pth/ lacks the second file, has a new third one
    docker_runner.ensure_image()
    assert env.downloads == []
    assert (env.pth / env.all[1]).read_bytes() == env.files[env.all[1]]
    assert env.fake.count("create") == 1 and env.fake.count("cp") == 1
    assert env.fake.count("rm") == 1
    assert len(env.fake.builds()) == 2


def test_recovery_uses_latest_when_the_df_image_is_absent(env):
    env.put(env.all[0], env.all[1])
    env.fake.add_registry(env.latest, env.image_files(*env.all))
    docker_runner.ensure_image()
    assert env.downloads == []
    assert (env.pth / env.all[2]).exists()
    assert env.fake.count("pull") == 2  # the df tag (a miss) and latest


def test_download_only_runs_for_what_recovery_cannot_supply(env):
    env.put(env.all[0])
    env.fake.add_local(env.ref, env.image_files(env.all[0]))
    env.downloadable = {n: env.files[n] for n in env.all[1:]}
    docker_runner.ensure_image(rebuild=True)
    assert env.downloads == ["download"]
    assert len(env.fake.builds()) == 2


def test_no_download_when_everything_is_present(env):
    env.put(*env.all)
    docker_runner.ensure_image(rebuild=True)
    assert env.downloads == []


def test_weight_missing_everywhere_blocks_the_build(env):
    env.put(env.all[0])
    with pytest.raises(RuntimeError, match="neither the existing image nor the download"):
        docker_runner.ensure_image()
    assert env.fake.count("buildx build") == 0


def test_recovered_file_failing_its_hash_is_discarded(env):
    env.put(env.all[0], env.all[1])
    bad = env.image_files(*env.all)
    bad[env.all[2]] = b"corrupt"
    env.fake.add_local(env.ref, bad)
    env.downloadable = {env.all[2]: env.files[env.all[2]]}
    docker_runner.ensure_image(rebuild=True)
    assert env.downloads == ["download"]
    assert (env.pth / env.all[2]).read_bytes() == env.files[env.all[2]]


def test_weights_not_in_the_manifest_are_dropped_and_listed(env, capsys):
    env.put(*env.all)
    old = env.image_files(*env.all)
    old["retired.pth"] = b"old"
    env.fake.add_local(env.ref, old)
    docker_runner.ensure_image(rebuild=True)
    assert "retired.pth" in capsys.readouterr().out
    assert "retired.pth" not in _weights_dockerfile()


def test_classic_store_refuses_to_build(env):
    env.put(*env.all)
    env.fake.containerd = False
    with pytest.raises(RuntimeError, match="containerd image store"):
        docker_runner.ensure_image()
    assert env.fake.count("buildx build") == 0 and env.fake.count("create") == 0
    assert env.fake.count("push") == 0


def test_push_failure_warns_and_continues(env, capsys):
    env.put(*env.all)
    env.fake.push_ok = False
    source = docker_runner.ensure_image()
    assert "could not push" in capsys.readouterr().out
    assert set(source.index) == set(env.all)
    assert docker_runner.image_record()["published"] is False


def test_publish_is_retried_while_the_registry_lacks_the_local_image(env):
    """A local RepoDigests entry is not proof of a push under the containerd store."""
    env.put(*env.all)
    env.fake.add_local(env.ref, env.image_files(*env.all), digest=False)
    docker_runner.ensure_image()
    assert env.fake.count("push") == 2 and env.fake.count("buildx build") == 0
    assert env.fake.count("tag") == 1
    docker_runner.reset_verification()
    docker_runner.ensure_image()
    assert env.fake.count("push") == 2  # published now; no more retries


def test_determinism_log_warns_when_a_layer_digest_changes(env, capsys):
    env.put(*env.all)
    docker_runner.ensure_image()
    log = json.loads((models.BUILD_ROOT / "docker" / "layers.json").read_text())
    assert set(log) == {_sha(env.files[n]) for n in env.all}
    assert "layer digest changed" not in capsys.readouterr().out
    docker_runner.reset_verification()
    docker_runner.ensure_image(rebuild=True)
    assert "layer digest changed" not in capsys.readouterr().out  # same digests
    env.fake.layer_salt = "different"
    docker_runner.reset_verification()
    docker_runner.ensure_image(rebuild=True)
    assert "layer digest changed" in capsys.readouterr().out


def test_rebuild_flag_rebuilds_when_nothing_else_needs_it(env):
    env.put(*env.all)
    env.fake.add_local(env.ref, env.image_files(*env.all))
    docker_runner.ensure_image(rebuild=True)
    assert len(env.fake.builds()) == 2 and env.fake.count("push") == 2


def test_no_docker_build_pulls_but_stops_where_a_build_is_needed(env):
    env.put(*env.all)
    with pytest.raises(RuntimeError, match="--no-docker-build"):
        docker_runner.ensure_image(build=False)
    assert env.fake.count("pull") == 1 and env.fake.count("buildx build") == 0
    env.fake.add_registry(env.ref, env.image_files(*env.all))
    docker_runner.reset_verification()
    assert docker_runner.ensure_image(build=False).index


def test_dry_run_makes_no_state_changing_call(env):
    env.put(env.all[0], env.all[1])
    plan = docker_runner.plan_image()
    assert plan.will_build
    text = plan.render()
    assert "build base" in text and "recover from" in text
    env.fake.add_registry(env.ref, env.image_files(*env.all))
    plan = docker_runner.plan_image()
    assert "pull" in plan.render() and not plan.will_build
    env.fake.add_local(env.ref, env.image_files(*env.all), digest=False)
    assert "retry docker push" in docker_runner.plan_image().render()
    assert docker_runner.plan_image(build=False, rebuild=True).error
    assert env.fake.mutating() == []


def test_dry_run_reports_classic_store_and_conflicts(env):
    env.put(*env.all)
    env.fake.containerd = False
    assert "containerd" in docker_runner.plan_image().error
    env.fake.add_local(env.ref, {env.all[0]: b"other"})
    assert "different bytes" in docker_runner.plan_image().error
    assert env.fake.mutating() == []


def test_image_weights_index_prefers_the_label(env):
    env.fake.add_local(env.ref, env.image_files(*env.all))
    assert docker_runner.image_weights_index() == {n: _sha(env.files[n]) for n in env.all}
    assert env.fake.count("run") == 0


def test_image_weights_index_falls_back_to_hashing_without_a_label(env):
    env.fake.add_local(env.ref, env.image_files(*env.all), labels=False)
    assert docker_runner.image_weights_index() == {n: _sha(env.files[n]) for n in env.all}
    assert env.fake.count("run") == 1


def test_echo_survives_a_console_without_unicode(monkeypatch):
    """Docker and pip progress bars must not crash a build on a cp1252 stdout (2026-10-21 build)."""
    import io

    raw = io.BytesIO()
    console = io.TextIOWrapper(raw, encoding="cp1252", errors="strict", newline="\n", write_through=True)
    monkeypatch.setattr(docker_runner.sys, "stdout", console)
    docker_runner._echo("#10 1.0 ━━━━ 1.2 MB done\n")
    assert raw.getvalue() == b"#10 1.0 ???? 1.2 MB done\n"


# --- required checkpoints (D29): a needed manifest weight missing from the image starts the rebuild


def _gap_setup(env):
    """pth/ and the image hold alpha and beta. gamma is in the manifest only (the RTMO case)."""
    env.put(*[n for n in env.all[:2]])
    env.fake.add_local(env.ref, env.image_files(*env.all[:2]))
    env.downloadable = {env.all[2]: env.files[env.all[2]]}


def test_without_required_the_gap_is_not_noticed(env):
    _gap_setup(env)
    docker_runner.ensure_image()
    assert env.fake.count("buildx build") == 0 and env.downloads == []


def test_required_manifest_weight_missing_from_image_and_pth_downloads_then_builds(env):
    _gap_setup(env)
    source = docker_runner.ensure_image(required=[env.all[2]])
    assert env.downloads == ["download"]
    assert len(env.fake.builds()) == 2 and env.fake.count("push") == 2
    assert set(source.index) == set(env.all)
    assert set(json.loads(env.fake.local[env.ref]["Config"]["Labels"][docker_runner.WEIGHTS_LABEL])) == set(env.all)
    docker_runner.reset_verification()
    docker_runner.ensure_image(required=[env.all[2]])  # now baked: nothing more
    assert len(env.fake.builds()) == 2


def test_required_weight_is_recovered_from_the_image_before_downloading(env):
    env.put(env.all[0])
    env.fake.add_local(env.ref, env.image_files(*env.all[:2]))
    env.downloadable = {env.all[2]: env.files[env.all[2]]}
    docker_runner.ensure_image(required=[env.all[1], env.all[2]])
    assert (env.pth / env.all[1]).is_file() and env.downloads == ["download"]


def test_required_gap_with_no_docker_build_stops_without_building(env):
    _gap_setup(env)
    with pytest.raises(RuntimeError, match="--no-docker-build"):
        docker_runner.ensure_image(build=False, required=[env.all[2]])
    assert env.fake.count("buildx build") == 0 and env.downloads == []


def test_required_name_outside_the_manifest_does_not_rebuild(env):
    _gap_setup(env)
    docker_runner.ensure_image(required=["not-in-manifest.pth"])
    assert env.fake.count("buildx build") == 0


def test_cached_verification_does_not_hide_a_later_required_gap(env):
    _gap_setup(env)
    docker_runner.ensure_image()
    docker_runner.ensure_image(required=[env.all[2]])
    assert len(env.fake.builds()) == 2


def test_dry_run_reports_the_required_gap(env):
    _gap_setup(env)
    assert not docker_runner.plan_image().will_build
    plan = docker_runner.plan_image(required=[env.all[2]])
    text = plan.render()
    assert plan.will_build and env.all[2] in text and "download" in text and "build base" in text
    assert docker_runner.plan_image(build=False, required=[env.all[2]]).error
    assert env.fake.mutating() == [] and env.downloads == []
