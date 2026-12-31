"""The tests of the plugin that need torch. They run in the environment of the plugin, which has no pytest.

    uv sync --project plugin --frozen --no-dev
    plugin/.venv/Scripts/python tests/plugin_env.py            # the tests; `plugin/.venv/bin/python` on Linux
    plugin/.venv/Scripts/python tests/plugin_env.py <folder>   # only write the small checkpoints, for tests/test_plugin.py
"""

import importlib
import pickle
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "plugin"))

import numpy as np
import onnx
import torch
from mmengine.registry import init_default_scope
from openmmlab_plugin import checkpoint as reader
from openmmlab_plugin import convert

SIDE = 64
POSE = {
    "type": "TopdownPoseEstimator", "data_preprocessor": {"type": "PoseDataPreprocessor", "mean": [123.675, 116.28, 103.53], "std": [58.395, 57.12, 57.375], "bgr_to_rgb": True},
    "backbone": {"type": "CSPNeXt", "arch": "P5", "expand_ratio": 0.5, "deepen_factor": 0.167, "widen_factor": 0.125, "out_indices": (4,), "channel_attention": True,
                 "norm_cfg": {"type": "SyncBN"}, "act_cfg": {"type": "SiLU"}, "init_cfg": {"type": "Pretrained", "checkpoint": "no-such-file.pth"}},
    "head": {"type": "RTMCCHead", "in_channels": 128, "out_channels": 3, "input_size": (SIDE, SIDE), "in_featuremap_size": (2, 2), "simcc_split_ratio": 2.0, "final_layer_kernel_size": 1,
             "gau_cfg": {"hidden_dims": 32, "s": 16, "expansion_factor": 2, "dropout_rate": 0.0, "drop_path": 0.0, "act_fn": "SiLU", "use_rel_bias": False, "pos_enc": False},
             "loss": {"type": "KLDiscretLoss"}, "decoder": {"type": "SimCCLabel", "input_size": (SIDE, SIDE), "sigma": (4.9, 5.66), "simcc_split_ratio": 2.0, "normalize": False, "use_dark": False}},
}
POSE_STEPS = [{"type": "LoadImage"}, {"type": "GetBBoxCenterScale"}, {"type": "TopdownAffine", "input_size": (SIDE, SIDE)}, {"type": "PackPoseInputs"}]
DETECTOR = {
    "type": "YOLOX", "data_preprocessor": {"type": "DetDataPreprocessor", "pad_size_divisor": 32},
    "backbone": {"type": "CSPDarknet", "deepen_factor": 0.33, "widen_factor": 0.125, "out_indices": (2, 3, 4), "norm_cfg": {"type": "BN"}, "act_cfg": {"type": "Swish"}},
    "neck": {"type": "YOLOXPAFPN", "in_channels": [32, 64, 128], "out_channels": 32, "num_csp_blocks": 1},
    "bbox_head": {"type": "YOLOXHead", "num_classes": 2, "in_channels": 32, "feat_channels": 32}, "test_cfg": {"score_thr": 0.01, "nms": {"type": "nms", "iou_threshold": 0.65}},
}
DETECTOR_STEPS = [{"type": "LoadImageFromFile"}, {"type": "Resize", "scale": (SIDE, SIDE), "keep_ratio": True}, {"type": "Pad", "pad_to_square": True, "pad_val": {"img": (114.0, 114.0, 114.0)}}, {"type": "PackDetInputs"}]
NAMES = {"keypoint_id2name": {0: "tip", 1: "middle", 2: "base"}, "skeleton_links": [(0, 1), (1, 2)]}


def config(model, steps, **more):
    return "".join(f"{k} = {v!r}\n" for k, v in {"model": model, "test_dataloader": {"dataset": {"pipeline": steps}}, **more}.items())


def save(file, model, text, names):
    """A checkpoint with random weights. Those of a detector are small, because random ones give infinite boxes."""
    library = "mmdet" if model["type"] == "YOLOX" else "mmpose"
    importlib.import_module(library + ".models")
    init_default_scope(library)
    torch.manual_seed(0)
    network = importlib.import_module(library + ".registry").MODELS.build(reader._safe_model(model))
    for weight in network.parameters():
        weight.data *= 0.2 if library == "mmdet" else 1
    torch.save({"meta": {"cfg": text, "dataset_meta": names}, "state_dict": network.state_dict(), "optimizer": {"hook": _Object()}}, file)
    return file


class _Object:
    """A class of the training, which the plugin must not need."""


def write_checkpoints(folder):
    folder.mkdir(parents=True, exist_ok=True)
    pose, detector = config(POSE, POSE_STEPS), config(DETECTOR, DETECTOR_STEPS)
    save(folder / "pose.pth", POSE, pose, NAMES)
    save(folder / "no_names.pth", POSE, pose, {})
    save(folder / "no_config.pth", POSE, "", NAMES)
    save(folder / "detector.pth", DETECTOR, detector, {"classes": ("dog", "cat")})
    (folder / "pose_config.py").write_text(pose, encoding="utf-8")
    (folder / "other_config.py").write_text("dataset_info = dict(name='x')\n", encoding="utf-8")


class Plugin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.temporary.name)
        write_checkpoints(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def read(self, name, text=None):
        return reader.read_checkpoint(self.folder / name, text)

    def test_a_model_part_that_opens_a_file_is_dropped(self):
        marker = self.folder / "ran"
        (self.folder / "harm.py").write_text(f"open({str(marker)!r}, 'w').write('x')\ndataset_info = dict()\n", encoding="utf-8")
        remote = {"type": "Pretrained", "checkpoint": "https://example.invalid/x.pth"}
        harmful = {**POSE, "metainfo": {"from_file": str(self.folder / "harm.py")}, "pretrained": remote["checkpoint"], "init_cfg": remote,
                   "backbone": {**POSE["backbone"], "init_cfg": remote}, "head": {**POSE["head"], "init_cfg": remote}}
        data = torch.load(self.folder / "pose.pth", pickle_module=reader.SAFE_PICKLE)
        torch.save({"meta": {**data["meta"], "cfg": config(harmful, POSE_STEPS)}, "state_dict": data["state_dict"]}, self.folder / "harmful.pth")
        checkpoint = self.read("harmful.pth")
        with mock.patch("socket.socket.connect", side_effect=AssertionError("the plugin used the network")):
            convert.build(checkpoint)
        self.assertFalse(marker.exists())
        for word in ("metainfo", "init_cfg", "pretrained", "example.invalid"):
            self.assertNotIn(word, str(checkpoint.model))

    def test_a_torchscript_file_is_refused_when_python_sees_no_zip(self):
        class Script(torch.nn.Module):
            def forward(self, x):
                return x

        torch.jit.script(Script()).save(self.folder / "script.pth")
        data = bytearray((self.folder / "script.pth").read_bytes())
        end, comment = data.rfind(b"PK\x05\x06"), b"PK\x05\x06xx"
        data[end + 20:end + 22] = struct.pack("<H", len(comment))
        (self.folder / "hidden.pth").write_bytes(data + comment)
        with mock.patch("torch.jit.load", side_effect=AssertionError("the file ran")):
            for name in ("script.pth", "hidden.pth"):
                with self.assertRaisesRegex(reader.CheckpointError, "TorchScript"):
                    self.read(name)

    def test_an_old_file_cannot_change_an_allowed_function(self):
        def text(value):
            return b"X" + struct.pack("<I", len(value)) + value.encode()

        target = (self.folder / "planted").as_posix()
        code = (b"\x80\x02ctorch._utils\n_rebuild_tensor\nq\x00}" + text("dump_patches") + b"\x88s}" + text("__name__") + text(target) + b"s\x86b0("
                + text("module") + b"h\x00" + text("source.py") + text("text of the attacker") + b"tQ.")
        with open(self.folder / "old.pth", "wb") as file:
            for part in (torch.serialization.MAGIC_NUMBER, torch.serialization.PROTOCOL_VERSION, {"little_endian": True}):
                pickle.dump(part, file, protocol=2)
            file.write(code)
            pickle.dump([], file, protocol=2)
        with self.assertRaises(reader.CheckpointError):
            self.read("old.pth")
        self.assertEqual(list(self.folder.glob("planted*")), [])
        self.assertFalse(hasattr(torch._utils._rebuild_tensor, "dump_patches"))

    def test_the_old_file_format_is_read(self):
        data = torch.load(self.folder / "pose.pth", pickle_module=reader.SAFE_PICKLE)
        torch.save({"meta": data["meta"], "state_dict": data["state_dict"]}, self.folder / "old_format.pth", _use_new_zipfile_serialization=False)
        self.assertEqual(self.read("old_format.pth").names, ("tip", "middle", "base"))

    def test_the_two_files_of_each_kind_agree_and_a_changed_one_is_refused(self):
        for name, wrong in (("pose.pth", "cls_x"), ("detector.pth", "conv_cls")):
            with self.subTest(name):
                checkpoint, folder = self.read(name), self.folder / name.partition(".")[0]
                folder.mkdir()
                net = convert.build(checkpoint)
                converted = convert.convert(net, checkpoint, folder, "m")
                self.assertEqual(sorted(converted.files), ["fp16", "fp32"])
                self.assertEqual(sorted(p.name for p in folder.iterdir()), ["m_b3_fp16.onnx", "m_b3_fp32.onnx"])
                self.assertTrue(all(len(o) == 3 for o in converted.outputs.values()))
                half = onnx.load(str(folder / "m_b3_fp16.onnx"))
                self.assertIn(onnx.TensorProto.FLOAT16, {w.data_type for w in half.graph.initializer})
                self.assertEqual(half.graph.input[0].type.tensor_type.elem_type, onnx.TensorProto.FLOAT)
                write = convert.write_onnx

                def changed(net, height, width, batch, path, outputs):
                    write(net, height, width, batch, path, outputs)
                    model = onnx.load(str(path))
                    hits = [w for w in model.graph.initializer if wrong in w.name]
                    hits = hits or [w for w in model.graph.initializer if w.name.startswith("onnx::MatMul")]
                    self.assertTrue(hits)
                    for weight in hits:
                        weight.CopyFrom(onnx.numpy_helper.from_array(onnx.numpy_helper.to_array(weight) * np.float32(0), weight.name))
                    onnx.save(model, str(path))

                with mock.patch.object(convert, "write_onnx", changed), self.assertRaisesRegex(reader.CheckpointError, "other results"):
                    convert.convert(net, checkpoint, folder, "changed")

    def test_the_difference_shows_a_wrong_small_score_and_a_nan(self):
        scores = np.full((3, 4), 1e-4, np.float32)
        self.assertGreater(convert.largest_difference([scores], [np.zeros_like(scores)]), convert.LIMIT)
        self.assertTrue(np.isnan(convert.largest_difference([scores, scores], [scores, np.full_like(scores, np.nan)])))
        self.assertEqual(convert.largest_difference([scores], [scores[:2]]), float("inf"))

    def test_one_other_value_does_not_refuse_the_half_precision_file(self):
        """Two classes with almost the same score can change places in fp16. The score of the anchor is then 0."""
        scores = np.full((3, 400), 0.5, np.float32)
        one, many = scores.copy(), scores.copy()
        one[0, 0], many[:, :10], nan = 0, 0, np.where(np.arange(400) < 10, np.nan, scores)
        self.assertLessEqual(convert.wrong_share([scores], [one]), convert.HALF_SHARE)
        self.assertGreater(convert.wrong_share([scores], [many]), convert.HALF_SHARE)
        self.assertGreater(convert.wrong_share([scores], [nan]), convert.HALF_SHARE)

    def test_a_number_that_is_too_large_gives_no_half_precision_file(self):
        checkpoint = self.read("pose.pth")
        with mock.patch.object(convert, "HALF_LARGEST", 0.001):
            self.assertEqual(list(convert.convert(convert.build(checkpoint), checkpoint, self.folder, "large").files), ["fp32"])
        self.assertFalse((self.folder / "large_b3_fp16.onnx").exists())

    def test_a_large_sum_between_two_kept_nodes_stays_float32(self):
        """The head of RTMPose has these nodes. The sum of the squares is too large for fp16, and its root is not."""
        make, value = onnx.helper.make_node, onnx.helper.make_tensor_value_info
        two, half = (onnx.numpy_helper.from_array(np.float32(v), n) for v, n in ((2, "two"), (0.5, "half")))
        graph = onnx.helper.make_graph(
            [make("Abs", ["input"], ["a"], "abs"), make("Pow", ["a", "two"], ["b"], "square"), make("ReduceSum", ["b", "axes"], ["c"], "sum"),
             make("Pow", ["c", "half"], ["d"], "root"), make("Div", ["a", "d"], ["out"], "divide")], "norm",
            [value("input", onnx.TensorProto.FLOAT, [3, 4])], [value("out", onnx.TensorProto.FLOAT, [3, 4])],
            [two, half, onnx.numpy_helper.from_array(np.array([-1], np.int64), "axes")])
        model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 18)], ir_version=8)
        batch = np.full((3, 4), 300, np.float32)
        converted = convert.to_half(onnx.ModelProto.FromString(model.SerializeToString()), batch)
        np.testing.assert_allclose(convert._run(converted.SerializeToString(), batch)[0], 0.5, atol=1e-3)

    def test_settings_that_do_not_fit_give_a_sentence(self):
        for change in ({"out_channels": 4}, {"no_such_setting": 1}):
            with self.assertRaisesRegex(reader.CheckpointError, "do not fit"):
                convert.build(self.read("pose.pth", config({**POSE, "head": {**POSE["head"], **change}}, POSE_STEPS)))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        write_checkpoints(Path(sys.argv[1]))
    else:
        unittest.main()
