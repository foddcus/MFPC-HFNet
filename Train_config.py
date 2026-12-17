"""Named SOC experiments from Tables 4, 5, F1, F4 and I1.
实验配置按表组织。入口只使用本折的先验，单模态不加载其他传感器。
"""

from dataclasses import dataclass, replace

ALL = ("image", "hyper", "nir")
SCALE = {"3HF": 1024, "2HF": 512, "1HF": 256, "Low": 128}
PCA = {
    "A": ("random", False, "equal"),
    "B": ("all", False, "equal"),
    "C": ("all", True, "equal"),
    "D": ("screened", True, "equal"),
    "E": ("screened", True, "eigvals"),
}
# Table 5. Same spectral branches, image sizes as evaluated. / 表 5 图像主干与分辨率。
ENCODERS = (
    ("resnet50", 256),
    ("resnext101_64x4d", 256),
    ("resnext101_64x4d", 512),
    ("efficientnet_b0", 224),
    ("efficientnet_b4", 380),
    ("efficientnet_b7", 600),
    ("efficientnet_v1_1024", 1024),
    ("efficientnet_v2_b0", 224),
    ("efficientnet_v2_s", 384),
    ("efficientnet_v2_l", 480),
    ("efficientnet_v2_1024", 1024),
    ("vit_l_16", 256),
    ("swin_transformer_v2_small", 256),
    ("swin_transformer_v2_base", 384),
    ("convnext_small", 256),
    ("convnext_large", 384),
    ("convnext_xlarge", 512),
    ("mobilenetv4_conv_small", 256),
    ("mobilenetv4_conv_medium", 320),
    ("mobilenetv4_conv_large", 448),
)
SOURCES = {
    "spectrum": ("hyper",),
    "swir": ("nir",),
    "image": ("image",),
    "spectrum-swir": ("hyper", "nir"),
    "image-swir": ("image", "nir"),
    "image-spectrum": ("image", "hyper"),
    "3HF": ALL,
}


@dataclass(frozen=True)
class Experiment:
    name: str
    variant: str = "3HF"
    inputs: tuple[str, ...] = ALL
    side: int = 1024
    batch: int = 12
    learning_rate: float = 1e-4
    weight_decay: float = 3e-4
    encoder: str = ""
    group: str = ""
    lofo: bool = False

    @property
    def prior(self):
        return "image" in self.inputs and not self.encoder

    @property
    def matched(self):
        return bool(self.group)

    @property
    def rounds(self):
        return 7 if self.lofo else 8


def experiments():
    """Select the actual 1HF group D in Table 5, with E as a separate control.
    D 组在相同容量下近似均分通道。E 组按特征值权重分配，不替代 D。
    """
    main = {
        name: Experiment(name, variant=name, side=side, batch=12 if side == 1024 else 32)
        for name, side in SCALE.items()
    }
    inputs = {
        name: Experiment(name, inputs=data, batch=10 if "image" in data else 256, weight_decay=0.001)
        for name, data in SOURCES.items()
        if name != "3HF"
    }
    # Full model is fitted with its own settings and shared across comparisons.
    # 对照组合独立训练；主模型是表 4 和表 5 共用的同一配置。
    inputs["3HF"] = main["3HF"]
    enc = {
        f"{key}@{n}": Experiment(
            f"{key}@{n}", encoder=key, variant="", side=n, batch=32, weight_decay=1e-4
        )
        for key, n in ENCODERS
    }
    ctrl = {g: replace(main["1HF"], name=g, group=g) for g in PCA}
    lofo = {
        key: replace(spec, lofo=True)
        for key, spec in {**main, **enc}.items()
        if not spec.encoder.startswith(("resnet", "resnext", "convnext"))
    }
    source_lofo = {
        key: replace(
            main["3HF"], lofo=True, name=key, inputs=SOURCES[key], batch=11 if key != "3HF" else 12
        )
        for key in ("image", "image-swir", "3HF")
    }
    return {
        "main": main,
        "inputs": inputs,
        "backbones": {**enc, **main},
        "pca": ctrl,
        "lofo": lofo,
        "lofo-inputs": source_lofo,
    }


def build_model(spec, prior=None, *, pretrained=True):
    """No test labels, measured projections or bundled model files are used here.
    折内计算投影矩阵。仅 Swin 使用公开预训练权重，离线检查可显式关掉。
    """
    if spec.encoder:
        from Model_CompareBackbones import CompareBackboneMultiModalRegressor

        return CompareBackboneMultiModalRegressor(
            spec.encoder, 1, expected_image_hw=(spec.side, spec.side), swin_weights=pretrained
        )
    if spec.prior and not prior:
        raise ValueError("Fit PCA using the training subset first")
    from Model_MFPCHFNet import InputAblationSOCRegressionModel, SOCRegressionModel

    kwargs = dict(structure=spec.variant, pca_priors=prior, expected_image_hw=(spec.side, spec.side))
    if spec.matched:
        from Model_PcaAblation import MatchedProjectionModel

        source, frozen, allocation = PCA[spec.group]
        return MatchedProjectionModel(
            dict(projection=source, freeze=frozen, allocation=allocation),
            active_inputs=spec.inputs,
            **kwargs,
        )
    if spec.inputs != ALL:
        return InputAblationSOCRegressionModel(active_inputs=spec.inputs, **kwargs)
    if spec.variant == "1HF":
        kwargs["allocation_source"] = "equal"
    return SOCRegressionModel(**kwargs)
