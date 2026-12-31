"""The conversation with the user. FreeMoCap starts this module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from freemocap_plugin_kit import PluginError, connect
from pydantic import BaseModel, Field, FilePath, field_validator

from openmmlab_plugin import describe
from openmmlab_plugin.checkpoint import Checkpoint, CheckpointError, ConfigNeededError, read_checkpoint

OWN = "own"  # the choice of a detector that the user trained; a catalog key has an `@`


def _is_checkpoint(file: Path) -> Path:
    if file.suffix.lower() != ".pth":
        raise ValueError("Choose a file that ends with .pth.")
    return file


class ChooseModel(BaseModel):
    """Choose the .pth file that your training saved. The plugin converts RTMPose and RTMW models, which find points, and YOLOX models, which find the subject."""

    checkpoint: FilePath = Field(title="Checkpoint file (.pth)")
    _suffix = field_validator("checkpoint")(_is_checkpoint)


class ChooseConfig(BaseModel):
    """The checkpoint does not hold the settings of its model. Choose the config file (.py) that the training saved in its work folder, often `work_dirs`."""

    config: FilePath = Field(title="Config file (.py)")


class ChooseDetector(BaseModel):
    """Choose the .pth file of the YOLOX model that finds the subject."""

    checkpoint: FilePath = Field(title="Checkpoint file (.pth)")
    _suffix = field_validator("checkpoint")(_is_checkpoint)


class DetectorSettings(BaseModel):
    """Tell how sure the detector must be. A lower number finds the subject more often, and finds wrong things more often."""

    confidence: float = Field(0.5, title="Lowest confidence", ge=0.05, le=0.95)


class DescribeModel(BaseModel):
    """Tell how FreeMoCap must show the model."""

    name: str = Field(title="Name", min_length=1, max_length=40)
    license: Literal["Apache-2.0", "MIT", "CC-BY-4.0", "CC-BY-NC-4.0", "unknown"] = Field(title="License of your model")
    picture: Optional[FilePath] = Field(
        None, title="Test picture", description="Optional. A picture that the subject fills. You then see what the converted model finds in it.")

    @field_validator("name")
    @classmethod
    def _has_letters(cls, name: str) -> str:
        try:
            describe.model_id_for(name)
        except CheckpointError as error:
            raise ValueError(str(error)) from error
        return name

    @field_validator("picture")
    @classmethod
    def _is_picture(cls, file: Optional[Path]) -> Optional[Path]:
        from openmmlab_plugin import picture

        try:
            if file:
                picture.read(file)
        except CheckpointError as error:
            raise ValueError(str(error)) from error
        return file


def _ask_checkpoint(host: Any, screen: Any) -> Checkpoint:
    """Ask for a checkpoint, and for each fact that is not in it."""
    file = host.ask(screen).checkpoint
    host.progress(None, "Reading the checkpoint")
    try:
        checkpoint = read_checkpoint(file)
    except ConfigNeededError:
        checkpoint = read_checkpoint(file, host.ask(ChooseConfig).config.read_text(encoding="utf-8", errors="replace"))
    if checkpoint.names:
        return describe.with_names(checkpoint, checkpoint.names)
    what = "points" if checkpoint.kind == "pose" else "things to detect"
    screen = {
        "title": f"Name the {what}", "type": "object", "required": ["names"],
        "description": f"The checkpoint has no name for each of its {checkpoint.count} {what}. Give the names in the order of the training labels.",
        "properties": {"names": {"title": "Names", "type": "array", "items": {"type": "string"}, "minItems": checkpoint.count, "maxItems": checkpoint.count}},
    }
    return describe.with_names(checkpoint, host.ask(screen)["names"])


def _ask_subject(host: Any, detector: Checkpoint) -> tuple[int, float]:
    """The class that the detector must find, and its lowest confidence."""
    subject = 0
    if detector.count > 1:
        subject = host.choose("Subject", dict(enumerate(detector.names)), "Choose the one thing that the detector must find.")
    return subject, host.ask(DetectorSettings).confidence


def _convert(host: Any, checkpoint: Checkpoint, model_id: str, subject: int, picture: Path | None, start: float, span: float) -> tuple[str, dict[str, list[int]]]:
    """Convert and compare one model. Return the SHA-256 and the output shapes."""
    from openmmlab_plugin import convert
    from openmmlab_plugin import picture as pictures
    from openmmlab_plugin.networks import DETECTOR_OUTPUTS, POSE_OUTPUTS

    what = "point model" if checkpoint.kind == "pose" else "detector"
    host.progress(start, f"Converting the {what}")
    net, file = convert.build(checkpoint, subject), describe.onnx_file(host.work_folder, model_id, checkpoint)
    sha256 = convert.convert(net, checkpoint, file)
    host.progress(start + span * 0.6, f"Comparing the {what} with the original")
    frame = pictures.read(picture) if picture else None
    outputs = convert.compare(net, checkpoint, file, None if frame is None else pictures.tensor(checkpoint, frame))
    if frame is not None:
        drawn = host.work_folder / f"{model_id}.png"
        pictures.draw(checkpoint, frame, outputs, drawn)
        title = "The points" if checkpoint.kind == "pose" else f"The best box (confidence {outputs[1][0].max():.2f})"
        host.show_picture(drawn, title)
    names = POSE_OUTPUTS if checkpoint.kind == "pose" else DETECTOR_OUTPUTS
    return sha256, {n: list(o.shape) for n, o in zip(names, outputs, strict=True)}


def _run(host: Any) -> None:
    model = _ask_checkpoint(host, ChooseModel)
    pose = model if model.kind == "pose" else None
    detector, installed, subject, confidence = None if pose else model, None, 0, 0.0
    if pose:
        host.notice(f"The model finds {pose.count} points: {', '.join(pose.names[:30])}{', ...' if pose.count > 30 else ''}.")
        options = {f"{m['key']} {size}": f"{m['name']}, size {size}" for m in host.list_models() if "object_detector" in m["roles"] for size in m["sizes"]}
        choice = host.choose("Detector", {**options, OWN: "A YOLOX model that I trained"},
                             "The model needs a detector that finds the subject first. A person detector does not find animals or objects.")
        if choice == OWN:
            detector = _ask_checkpoint(host, ChooseDetector)
            if detector.kind != "detector":
                raise PluginError("The second checkpoint is not a YOLOX detector.")
        else:
            key, _, size = choice.rpartition(" ")
            installed = {"key": key, "size": size}
    if detector:
        subject, confidence = _ask_subject(host, detector)
    while True:
        about = host.ask(DescribeModel)
        model_id = describe.model_id_for(about.name)
        detector_id = f"{model_id}-detector" if pose else model_id
        if all(host.claim_name(i) for i in ([model_id] if pose else []) + ([detector_id] if detector else [])):  # before the long work
            break
        host.notice("Give the model another name.")

    files: dict[str, list[Path]] = {"models": [], "pipelines": [], "landmark_schemas": []}
    share = 0.45 if pose and detector else 0.9
    if detector:
        sha256, shapes = _convert(host, detector, detector_id, subject, about.picture, 0.05, share)
        name = f"{about.name} detector" if pose else about.name
        files["models"].append(describe.write_detector(host.work_folder, detector, detector_id, name, about.license, sha256, shapes, subject, confidence))
        installed = {"key": describe.key_of(detector_id), "size": describe.size_name(detector)}
    if pose and installed:
        sha256, shapes = _convert(host, pose, model_id, 0, about.picture, 0.95 - share, share)
        for kind, paths in describe.write_pose(host.work_folder, pose, model_id, about.name, about.license, sha256, shapes, installed).items():
            files[kind] += paths
        host.notice("The confidence of each point is approximate: it uses the scale of a similar published model.")
    else:
        host.notice("This model finds a box, not points. To track with it, convert a point model and choose this detector.")
    host.progress(0.98, "Handing the model to FreeMoCap")
    host.done(**files)


def main() -> None:
    with connect() as host:
        try:
            _run(host)
        except CheckpointError as error:
            raise PluginError(str(error)) from error


if __name__ == "__main__":
    main()
