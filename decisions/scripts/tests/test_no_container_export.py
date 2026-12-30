"""The readers refuse a checkpoint or a config that would run code."""

import io
import os
import pickle

import pytest
from no_container_export import Unpickler, read_config, safe_model


class _Call:
    def __reduce__(self):
        return os.getcwd, ()


def test_a_checkpoint_that_calls_a_function_is_refused() -> None:
    with pytest.raises(pickle.UnpicklingError, match="getcwd"):
        Unpickler(io.BytesIO(pickle.dumps({"state_dict": _Call()}))).load()


def test_a_config_is_read_as_data() -> None:
    text = "a = -1\nb = dict(c=[1, (2, None)], d=dict({'e/': 'f'}))\n"
    assert read_config(text) == {"a": -1, "b": {"c": [1, (2, None)], "d": {"e/": "f"}}}


@pytest.mark.parametrize("text", ["import os", "a = open('x')", "a = b.c", "a = dict(**b)", "a = {**{}}", "a = dict([1])", "print(1)", "a = b = 1", "a.b = 1"])
def test_a_config_with_code_is_refused(text: str) -> None:
    with pytest.raises(ValueError):
        read_config(text)


def test_a_model_keeps_only_registered_type_names() -> None:
    model = {"type": "mmpose.models.CSPNeXt", "init_cfg": {"type": "Pretrained", "checkpoint": "x"}, "act_cfg": [{"type": "torch.nn.SiLU"}]}
    assert safe_model(model) == {"type": "CSPNeXt", "act_cfg": [{"type": "SiLU"}]}


@pytest.mark.parametrize("bad", [{"type": "subprocess.getoutput", "cmd": "x"}, {"type": "mmpose.models.os.system"}, {"type": "print()"}, {"type": "BN", "_scope_": "x"}])
def test_a_model_with_another_type_is_refused(bad: dict) -> None:
    with pytest.raises(ValueError):
        safe_model({"type": "YOLOX", "neck": [{"a": bad}]})
