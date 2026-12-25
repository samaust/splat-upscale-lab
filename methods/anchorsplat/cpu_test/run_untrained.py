"""Run AnchorSplat end to end on the CPU with random weights.

This checks the install, the model code and the .ply reading and writing without a GPU.
The output splat is NOT an upscaled result. Run from the AnchorSplat source folder:
    python run_untrained.py INPUT.ply OUTPUT.ply {1,20}
"""
import sys
import tempfile
from pathlib import Path

import spconv.pytorch.ops as spconv_ops
import torch
from absl import app

import inference_external

_indice_conv = spconv_ops.indice_conv


def indice_conv_with_cpu_bias(features, filters, *args, bias=None, **kwargs):
    """spconv's CPU convolution rejects a bias, so add it afterwards."""
    if features.is_cuda:
        return _indice_conv(features, filters, *args, bias=bias, **kwargs)
    out = _indice_conv(features, filters, *args, **kwargs)
    return out if bias is None else out + bias


def main():
    source, output, factor = sys.argv[1], sys.argv[2], int(sys.argv[3])
    binding = f"FeaturePredictor.point_multiply_factor={factor}"
    spconv_ops.indice_conv = indice_conv_with_cpu_bias
    torch.manual_seed(0)

    gin = inference_external.gin
    gin.parse_config_files_and_bindings(
        inference_external.DEFAULT_GIN_FILES,
        inference_external.DEFAULT_GIN_PARAMS + [binding],
        skip_unknown=True,
    )
    with tempfile.TemporaryDirectory() as tmp:
        weights = str(Path(tmp) / "untrained.pth")
        torch.save(inference_external.FeaturePredictor().state_dict(), weights)
        gin.clear_config()  # building a model locks the config; the real script sets it again
        app.run(
            inference_external.main,
            argv=["inference", "--weights", weights, "--input_ply", source, "--output_ply", output,
                  "--model_type", "inria", "--gin_param", binding],
        )


if __name__ == "__main__":
    main()
