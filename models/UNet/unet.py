from plain_conv_encoder import PlainConvEncoder
from residual import BasicBlockD, BottleneckD
from residual_encoders import ResidualEncoder
from unet_decoder import UNetDecoder
from torch import nn
import torch


class InitWeights_He(object):
    def __init__(self, neg_slope: float = 1e-2):
        self.neg_slope = neg_slope

    def __call__(self, module):
        if isinstance(module, nn.Conv3d) or isinstance(module, nn.Conv2d) or isinstance(module, nn.ConvTranspose2d) or isinstance(module, nn.ConvTranspose3d):
            nn.init.kaiming_normal_(module.weight, a=self.neg_slope)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)


def init_last_bn_before_add_to_0(module):
    if isinstance(module, BasicBlockD):
        nn.init.constant_(module.conv2.norm.weight, 0)
        nn.init.constant_(module.conv2.norm.bias, 0)
    if isinstance(module, BottleneckD):
        nn.init.constant_(module.conv3.norm.weight, 0)
        nn.init.constant_(module.conv3.norm.bias, 0)

class PlainConvUNet(nn.Module):
    norm_ops = {
        "Instance2d": nn.InstanceNorm2d,
        "BatchNorm2d": nn.BatchNorm2d,
    }

    non_lins = {
        "LeakyReLU": nn.LeakyReLU,
        "GELU": nn.GELU,
    }
    def __init__(
        self,
        config
    ):
        """
        nonlin_first: if True you get conv -> nonlin -> norm. Else it's conv -> norm -> nonlin
        """
        super().__init__()
        self.register_buffer("step", torch.ones(1) * 0)
        self.key_to_encoder = "encoder.stages"  # Contains the stem as well.
        self.key_to_stem = "encoder.stages.0"
        self.keys_to_in_proj = (
            "encoder.stages.0.0.convs.0.all_modules.0",
            "encoder.stages.0.0.convs.0.conv",  # duplicate of above
        )
        n_conv_per_stage = config.model.n_conv_per_stage
        n_conv_per_stage_decoder = config.model.n_conv_per_stage_decoder


        if isinstance(config.model.n_conv_per_stage, int):
            n_conv_per_stage = [config.model.n_conv_per_stage] * config.model.n_stages
        if isinstance(config.model.n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [config.model.n_conv_per_stage_decoder] * (config.model.n_stages - 1)
        assert len(n_conv_per_stage) == config.model.n_stages, (
            "n_conv_per_stage must have as many entries as we have "
            f"resolution stages. here: {config.model.n_stages}. "
            f"n_conv_per_stage: {n_conv_per_stage}"
        )
        assert len(n_conv_per_stage_decoder) == (config.model.n_stages - 1), (
            "n_conv_per_stage_decoder must have one less entries "
            f"as we have resolution stages. here: {config.model.n_stages} "
            f"stages, so it should have {config.model.n_stages - 1} entries. "
            f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        )

        if config.model.norm_op not in self.norm_ops:
            raise KeyError(
                f"Invalid normalization {config.model.norm_op}. "
                "You can use the string Instance2d or BatchNorm2d."
            )
        if config.model.nonlin not in self.non_lins:
            raise KeyError(
                f"Invalid nonlinearity {config.model.nonlin}. "
                "You can use the string LeakyReLU or GELU."
            )
        self.encoder = PlainConvEncoder(
            config.data.num_channels,
            config.model.n_stages,
            config.model.features_per_stage,
            config.model.dimension,
            config.model.kernel_sized,
            config.model.strides,
            n_conv_per_stage,
            config.model.conv_bias,
            self.norm_ops[config.model.norm_op],
            config.model.norm_op_kwargs,
            config.model.dropout,
            self.non_lins[config.model.nonlin],
            config.model.nonlin_kwargs,
            return_skips=True,
            nonlin_first=config.model.nonlin_first,
        )
        self.decoder = UNetDecoder(
            self.encoder, config.model.num_classes, n_conv_per_stage_decoder, config.model.deep_supervision, nonlin_first=config.model.nonlin_first
        )

    def forward(self, x):
        skips = self.encoder(x)
        return self.decoder(skips)

    def update_step(self, step, device):
        self.step = torch.ones(1, device=device) * step


    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)


class ResidualEncoderUNet(nn.Module):
    norm_ops = {
        "Instance2d": nn.InstanceNorm2d,
        "BatchNorm2d": nn.BatchNorm2d,
    }

    non_lins = {
        "LeakyReLU": nn.LeakyReLU,
        "GELU": nn.GELU,
    }

    def __init__(
        self,
        config
    ):
        super().__init__()
        self.register_buffer("step", torch.ones(1) * 0)
        self.key_to_encoder = "encoder.stages"
        self.key_to_stem = "encoder.stem"
        self.keys_to_in_proj = ("encoder.stem.convs.0.conv", "encoder.stem.convs.0.all_modules.0")
        n_blocks_per_stage = config.model.n_blocks_per_stage
        n_conv_per_stage_decoder = config.model.n_conv_per_stage_decoder

        if isinstance(config.model.n_blocks_per_stage, int):
            n_blocks_per_stage = [config.model.n_blocks_per_stage] * config.model.n_stages
        if isinstance(config.model.n_conv_per_stage_decoder, int):
            n_conv_per_stage_decoder = [config.model.n_conv_per_stage_decoder] * (config.model.n_stages - 1)
        assert len(n_blocks_per_stage) == config.model.n_stages, (
            "n_blocks_per_stage must have as many entries as we have "
            f"resolution stages. here: {config.model.n_stages}. "
            f"n_blocks_per_stage: {n_blocks_per_stage}"
        )
        assert len(n_conv_per_stage_decoder) == (config.model.n_stages - 1), (
            "n_conv_per_stage_decoder must have one less entries "
            f"as we have resolution stages. here: {config.model.n_stages} "
            f"stages, so it should have {config.model.n_stages - 1} entries. "
            f"n_conv_per_stage_decoder: {n_conv_per_stage_decoder}"
        )


        if config.model.norm_op not in self.norm_ops:
            raise KeyError(
                f"Invalid normalization {config.model.norm_op}. "
                "You can use the string Instance2d or BatchNorm2d."
            )
        if config.model.nonlin not in self.non_lins:
            raise KeyError(
                f"Invalid nonlinearity {config.model.nonlin}. "
                "You can use the string LeakyReLU or GELU."
            )
        

        self.encoder = ResidualEncoder(
            config.data.num_channels,
            config.model.n_stages,
            config.model.features_per_stage,
            config.model.dimension,
            config.model.kernel_sizes,
            config.model.strides,
            n_blocks_per_stage,
            config.model.conv_bias,
            self.norm_ops[config.model.norm_op],
            config.model.norm_op_kwargs,
            config.model.dropout,
            self.non_lins[config.model.nonlin],
            config.model.nonlin_kwargs,
            bottleneck_channels=config.model.bottleneck_channels,
            return_skips=True,
            disable_default_stem=False,
            stem_channels=config.model.stem_channels,
        )
        self.decoder = UNetDecoder(self.encoder, config.model.num_classes, n_conv_per_stage_decoder, config.model.deep_supervision)

    def forward(self, x):
        skips = self.encoder(x)
        return self.decoder(skips)

    def update_step(self, step, device):
        self.step = torch.ones(1, device=device) * step

    @staticmethod
    def initialize(module):
        InitWeights_He(1e-2)(module)
        init_last_bn_before_add_to_0(module)
