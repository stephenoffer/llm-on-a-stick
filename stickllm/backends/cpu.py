"""The host CPU: the float32 numpy reference, everywhere, with nothing to install.

This is the smallest complete backend, and a template for new ones.
"""

from . import Backend


class Cpu(Backend):
    name = "cpu"
    label = "Host CPU (float32 numpy reference)"
    short = "Host CPU"
    accelerator = False
    stage_labels = {"host": "host CPU"}

    def mode(self, params):
        return "host"

    def load(self, model_dir, context=256, weights="int4", block=8, profile=False, log=print, qat=False):
        from ..reference import ReferenceEngine
        from ..weights import load_model

        log("loading the float32 weights")
        return ReferenceEngine(*load_model(model_dir), max_len=context)
