"""Professional training + inference pipeline for RT-DETRv2 (PyTorch).

A reusable, UI-driven workflow layered on top of the official RT-DETRv2 code:

* register COCO datasets once (classes auto-detected, ids normalized),
* configure model variant + hyperparameters without hand-writing YAML,
* start / stop / resume training and watch it live,
* run inference that auto-adapts to the trained model's classes.
"""

__all__ = [
    "registry",
    "config_builder",
    "trainer",
    "inference",
]

__version__ = "1.0.0"
