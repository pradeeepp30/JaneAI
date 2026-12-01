"""Device adapter for the pinned FUSED forward path."""
from __future__ import annotations


def predict_edit(detector, image):
    """Use CPU float operations when the pinned FUSED path supplies FP16 input."""
    if detector.device.type != "cpu" or not hasattr(detector, "memory_format"):
        return detector.predict(image)
    detector.model.float()
    # Use the same stored weights and preprocessing. The pinned CUDA protocol
    # casts the CPU-path tensor to half before the forward, which CPU kernels
    # in the supported PyTorch build cannot execute against float normalization.
    hook = detector.model.register_forward_pre_hook(lambda _model, args: (args[0].float(),))
    try:
        return detector.predict(image)
    finally:
        hook.remove()
