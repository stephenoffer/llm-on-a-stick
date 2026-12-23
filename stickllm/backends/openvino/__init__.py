"""OpenVINO: the Intel Neural Compute Stick 2, and the same graphs on OpenVINO's CPU plugin.

The stick needs OpenVINO 2022.3, the last release with the MYRIAD plugin, which
scripts/myriad/setup.sh builds. A recent OpenVINO (pip install openvino) has no MYRIAD
plugin, but its CPU plugin runs exactly the graphs the stick would, so the
"openvino-cpu" backend checks them on any machine.

graph.py builds an FP16 transformer the Myriad X can run. A model whose FP16
weights fit in the stick's 512 MB stays resident (resident.py); a bigger one
sends its quantized weights over USB a layer at a time, every pass (streamed.py).
"""

from pathlib import Path

from .. import Backend

# FP16 weights that fit in the stick's 512 MB with room for the graph and its buffers.
RESIDENT_BYTES = 400e6
# graph.stage_of's stages; the stick splits matmuls between two kinds of unit.
STAGE_LABELS = {"unpack": "unpacking quantized weights", "elementwise": "elementwise and reshapes",
                "norm": "softmax and norms"}


def parameter_count(model_dir):
    """Billions of parameters in a checkpoint, from its file headers."""
    from ...weights import Checkpoint, ModelConfig

    config = ModelConfig.from_json(Path(model_dir) / "config.json")
    return Checkpoint(sorted(Path(model_dir).glob("*.safetensors")), config.prefix).parameter_count / 1e9


class OpenVinoBackend(Backend):
    device = ""  # the OpenVINO device name

    def mode(self, params):
        return "resident" if 2 * params * 1e9 <= RESIDENT_BYTES else "streamed"

    def load(self, model_dir, context=256, weights="int4", block=8, profile=False, log=print, qat=False):
        if self.mode(parameter_count(model_dir)) == "resident":
            from .resident import ResidentEngine

            return ResidentEngine(model_dir, max_len=context, device=self.device, log=log, profile=profile)
        from .streamed import StreamedEngine

        return StreamedEngine(model_dir, max_len=context, weight_format=weights, block=block, device=self.device,
                              log=log, profile=profile, qat=qat)


class Myriad(OpenVinoBackend):
    name = "myriad"
    label = "Intel Neural Compute Stick 2"
    short = "Stick"
    link = "USB"
    sensor = "Myriad X die"
    device = "MYRIAD"
    stage_labels = {"matmul": "matmuls on the SHAVE cores", "nce": "matmuls on the neural compute engine",
                    **STAGE_LABELS, "host": "USB and host"}

    def unavailable(self):
        try:
            from .graph import ov
        except ImportError:
            return "needs OpenVINO 2022.3 built with its MYRIAD plugin (scripts/myriad/setup.sh)"
        if "MYRIAD" in ov.Core().available_devices:
            return None
        if not ov.get_version().startswith("2022."):
            return (f"OpenVINO {ov.get_version().split('-')[0]} has no MYRIAD plugin; "
                    "the stick needs 2022.3 (scripts/myriad/setup.sh)")
        return "no stick found on USB; plug it in, or replug it if it stopped answering"


class OpenVinoCpu(OpenVinoBackend):
    name = "openvino-cpu"
    label = "OpenVINO CPU plugin (the stick's graphs, as a check)"
    short = "CPU plugin"
    accelerator = False
    device = "CPU"
    stage_labels = {"matmul": "matmuls", **STAGE_LABELS, "host": "Python and data copies"}

    def unavailable(self):
        try:
            from .graph import ov

            ov.Core().get_versions("CPU")  # loads only that plugin: listing every device would probe the stick
        except ImportError:
            return "needs OpenVINO with its CPU plugin (pip install openvino)"
        except RuntimeError:
            return f"OpenVINO {ov.get_version().split('-')[0]} here has no CPU plugin (pip install openvino)"
        return None
