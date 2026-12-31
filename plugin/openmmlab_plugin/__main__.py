"""The conversation with the user. FreeMoCap starts this module."""

from __future__ import annotations

import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

from freemocap_plugin_kit import PluginError, connect, converter
from pydantic import BaseModel, Field, FilePath, field_validator

from openmmlab_plugin import describe
from openmmlab_plugin.checkpoint import Checkpoint, CheckpointError, ConfigNeededError, DetectorCheckpoint, PoseCheckpoint, read_checkpoint

if TYPE_CHECKING:
    from openmmlab_plugin.convert import Converted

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
    license: Literal[tuple(converter.LICENSES)] = Field(title="License of your model")
    picture: Optional[FilePath] = Field(
        None, title="Test picture", description="Optional. A picture that the subject fills. You then see what the converted model finds in it.")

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


@dataclass(frozen=True)
class Finder:
    """A detector of the user, with the class that it must find and its lowest confidence."""

    checkpoint: DetectorCheckpoint
    subject: int
    confidence: float


def _ask_checkpoint(host: Any, screen: Any, wanted: type[Checkpoint] = Checkpoint) -> Checkpoint:
    """Ask for a checkpoint, and for each fact that is not in it. A file that cannot be used shows the screen again with the reason."""
    found: list[Checkpoint] = []

    def refuse(field: str, file: Path, config: str | None = None) -> dict[str, str]:
        host.progress(None, "Reading the checkpoint")
        try:
            checkpoint = read_checkpoint(file, config)
        except ConfigNeededError:
            return {field: "This file does not hold the settings of a model. Choose the config file of the same training run."} if config is not None else {}
        except CheckpointError as error:
            return {field: str(error)}
        if not isinstance(checkpoint, wanted):
            return {field: "This is not a YOLOX model. Choose a model that finds the subject."}
        found.append(checkpoint)
        return {}

    file = host.ask(screen, lambda answer: refuse("checkpoint", answer.checkpoint)).checkpoint
    if not found:
        host.ask(ChooseConfig, lambda answer: refuse("config", file, answer.config.read_text(encoding="utf-8", errors="replace")))
    return _ask_names(host, found[0])


def _ask_names(host: Any, checkpoint: Checkpoint) -> Checkpoint:
    """The checkpoint with a name for each point or class. Ask when the file does not give them, or when they are not unique."""
    reason = f"The checkpoint has no name for each of its {checkpoint.count} {checkpoint.parts}."
    if checkpoint.names:
        try:
            return describe.with_names(checkpoint, checkpoint.names)
        except ValueError as error:
            reason = f"FreeMoCap cannot use the names in the checkpoint. {error}"
    names = {"title": "Names", "type": "array", "items": {"type": "string"}, "minItems": checkpoint.count, "maxItems": checkpoint.count}

    def refuse(answer: dict[str, Any]) -> dict[str, str]:
        try:
            describe.with_names(checkpoint, answer["names"])
        except ValueError as error:
            return {"names": str(error)}
        return {}

    return describe.with_names(checkpoint, host.ask({
        "title": f"Name the {checkpoint.parts}", "type": "object", "required": ["names"], "properties": {"names": names},
        "description": f"{reason} Give the names in the order of the training labels."}, refuse)["names"])


def _ask_finder(host: Any, checkpoint: DetectorCheckpoint) -> Finder:
    subject = 0
    if checkpoint.count > 1:
        subject = host.choose("Subject", dict(enumerate(checkpoint.names)), "Choose the one thing that the detector must find.")
    return Finder(checkpoint, subject, host.ask(DetectorSettings).confidence)


def _ask_detector(host: Any) -> dict[str, str] | Finder:
    """The detector of a point model: the ``key`` and the ``size`` of an installed one, or one of the user."""
    options = {f"{m['key']} {size}": f"{m['name']}, size {size}" for m in host.list_models() if "object_detector" in m["roles"] for size in m["sizes"]}
    choice = host.choose("Detector", {**options, OWN: "A YOLOX model that I trained"},
                         "The model needs a detector that finds the subject first. A person detector does not find animals or objects.")
    if choice == OWN:
        return _ask_finder(host, _ask_checkpoint(host, ChooseDetector, DetectorCheckpoint))
    key, _, size = choice.rpartition(" ")
    return {"key": key, "size": size}


def _convert(host: Any, checkpoint: Checkpoint, model_id: str, picture: Path | None, start: float, subject: int = 0) -> Converted:
    """Convert and compare one model, and tell the result."""
    from openmmlab_plugin import convert
    from openmmlab_plugin import picture as pictures

    host.progress(start, f"Converting the {checkpoint.noun} and comparing it with the original")
    frame = pictures.read(picture) if picture else None
    folder = converter.model_folder(host.work_folder, describe.PLUGIN, model_id)
    converted = convert.convert(
        convert.build(checkpoint, subject), checkpoint, folder, describe.file_stem(checkpoint, model_id),
        None if frame is None else pictures.tensor(checkpoint, frame))
    host.notice(f"The converted {checkpoint.noun} gives the results of the original. The largest difference is {converted.difference:.5%} of the largest value.")
    if "fp16" not in converted.files:
        host.notice(f"The {checkpoint.noun} has no half-precision file, because its results would be too different. It can be slower on a graphics card.")
    if frame is not None:
        drawn = host.work_folder / f"{model_id}.png"
        host.show_picture(drawn, pictures.draw(checkpoint, frame, converted.outputs, drawn))
    return converted


def _convert_finder(host: Any, finder: Finder, model_id: str, name: str, about: DescribeModel, start: float) -> dict[str, Any]:
    """Convert a detector of the user. Return its sidecar."""
    converted = _convert(host, finder.checkpoint, model_id, about.picture, start, finder.subject)
    return describe.detector(finder.checkpoint, model_id, name, about.license, converted, finder.subject, finder.confidence)


def _import_detector(host: Any, checkpoint: DetectorCheckpoint) -> dict[str, list[dict[str, Any]]]:
    finder = _ask_finder(host, checkpoint)
    place = converter.ask_detector_place(host, [checkpoint.names[finder.subject]])
    about = host.ask_name(DescribeModel)
    model_id = converter.model_id(about.name)
    sidecar = _convert_finder(host, finder, model_id, about.name, about, 0.05)
    pipelines = [converter.detector_pipeline(place, describe.PLUGIN, model_id, about.name, describe.size_name(checkpoint))] if place else []
    return {"models": [sidecar], "pipelines": pipelines}


def _import_pose(host: Any, checkpoint: PoseCheckpoint) -> dict[str, list[dict[str, Any]]]:
    host.notice(f"The model finds {checkpoint.count} points: {', '.join(checkpoint.names[:30])}{', ...' if checkpoint.count > 30 else ''}.")
    detector, models = _ask_detector(host), []
    own = isinstance(detector, Finder)
    about = host.ask_name(DescribeModel, ("", "-detector") if own else ("",))
    model_id = converter.model_id(about.name)
    if own:
        detector_id = f"{model_id}-detector"
        models = [_convert_finder(host, detector, detector_id, f"{about.name} detector", about, 0.05)]
        detector = {"key": converter.model_key(describe.PLUGIN, detector_id), "size": describe.size_name(detector.checkpoint)}
    converted = _convert(host, checkpoint, model_id, about.picture, 0.5 if own else 0.05)
    host.notice("The confidence of each point is approximate: it uses the scale of a similar published model.")
    files = describe.pose(checkpoint, model_id, about.name, about.license, converted, detector)
    return {**files, "models": models + files["models"]}


def _run(host: Any) -> None:
    checkpoint = _ask_checkpoint(host, ChooseModel)
    files = _import_pose(host, checkpoint) if isinstance(checkpoint, PoseCheckpoint) else _import_detector(host, checkpoint)
    host.progress(0.98, "Handing the model to FreeMoCap")
    host.done(**converter.write_files(host.work_folder, **files))


def main() -> None:
    with connect() as host:
        try:
            _run(host)
        except CheckpointError as error:
            traceback.print_exc()  # the log has the cause, and the user gets the sentence
            raise PluginError(str(error)) from error


if __name__ == "__main__":
    main()
