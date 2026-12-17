"""Optional export of the validation-selected model to a user-owned output folder.
仅从当前进程导出，不依赖随代码分发的权重文件。输入维度固定，批大小动态。
"""

from pathlib import Path

import torch
from Train_config import ALL


def external_folder(path):
    root = Path(path).expanduser().resolve()
    if root.is_relative_to(Path(__file__).resolve().parent):
        raise ValueError("Choose an output directory outside the source tree")
    root.mkdir(parents=True, exist_ok=True)
    return root


class ActiveInputs(torch.nn.Module):
    def __init__(self, network, names):
        super().__init__()
        self.network = network
        self.names = names

    def forward(self, *values):
        inputs = {name: None for name in ALL}
        inputs.update(zip(self.names, values))
        return self.network(**inputs)


def export_model(network, spec, device, path):
    """The exported graph consumes corrected sensor arrays and returns SOC in g/kg.
    导出图只接受该模型启用的校正后信号，避免未启用的占位符进入模型。
    """
    path = Path(path)
    external_folder(path.parent)
    if path.exists():
        raise FileExistsError("Choose a new export path")
    dims = {"image": (8, spec.side, spec.side), "nir": (5,), "hyper": (681,)}
    args = tuple(torch.zeros((1, *dims[key]), device=device) for key in spec.inputs)
    wrapper = ActiveInputs(network.eval(), spec.inputs).eval()
    torch.onnx.export(
        wrapper,
        args,
        path,
        opset_version=18,
        dynamo=False,
        input_names=list(spec.inputs),
        output_names=["soc_g_kg"],
        dynamic_axes={key: {0: "batch"} for key in (*spec.inputs, "soc_g_kg")},
    )
