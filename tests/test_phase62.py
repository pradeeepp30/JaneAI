"""Phase 6.2 worker invariants without external checkpoints."""
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from src.api import runtime, server


def classifier():
    wrapper = runtime.WorkerClassifier(SimpleNamespace(architecture="dda", revision=None), device=torch.device("cpu"))
    wrapper._model = torch.nn.Linear(3, 2).eval()
    wrapper._processor = object()
    wrapper._label_mapping = object()
    wrapper._measure(wrapper.model)
    return wrapper


def test_cancel_before_transfer():
    model = classifier()

    def stop():
        raise InterruptedError

    model.cancel_check = stop
    with pytest.raises(InterruptedError):
        model.load()
    assert model._host_state is None


def test_host_restore_preserves_weights():
    model = classifier()
    state = model.model.state_dict()
    model._host_state = state
    model._model = torch.nn.Linear(3, 2)
    model.offload()
    assert model._host_state is None
    assert model.model.weight.data_ptr() == state["weight"].data_ptr()
    assert torch.equal(model.model.bias, state["bias"])


def test_memory_pressure_preserves_active(monkeypatch):
    model, idle = classifier(), classifier()
    monkeypatch.setattr(runtime.psutil, "virtual_memory", lambda: SimpleNamespace(available=100))
    model.cancel_check = lambda: None
    model.fallback_cache = {"active":model, "idle":idle}
    model.load()
    assert model.is_loaded and not idle.is_loaded


@pytest.mark.parametrize("size", [(128, 79), (641, 321), (3800, 2100)])
def test_preview_does_not_resize_original(size):
    source = Image.new("RGB", size, "navy")
    preview = server.encode_image(source)
    assert source.size == size and source.getpixel((0,0)) == (0,0,128)
    assert preview.startswith("data:image/jpeg;base64,")


def test_comparison_rejects_changed_detector_output():
    import copy
    import json
    from pathlib import Path
    from scripts.compare_phase62 import compare

    original = json.loads(Path("performance/phase62/before.json").read_text())
    changed = copy.deepcopy(original)
    changed["records"][0]["runs"][0]["outputs"]["p_fake"] = None
    with pytest.raises(AssertionError, match="quick"):
        compare(original, changed)

