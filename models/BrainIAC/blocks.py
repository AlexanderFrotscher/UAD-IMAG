from typing import Tuple, List, Union, Type
import torch
import torch.nn as nn
import numpy as np


class ConvolutionBlock(nn.Sequential):
    
    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        strides: Union[int, List[int], Tuple[int, ...]] = 1,
        kernel_size: Union[int, List[int], Tuple[int, ...]] = 3,
        act: str | None = None,
        norm: Union[None, Type[nn.Module]] = None,
        dropout: float | None = None,
        dilation: Union[int, List[int], Tuple[int, ...]] = 1,
        groups: int = 1,
        bias: bool = True,
        conv_only: bool = False,
        is_transposed: bool = False,
        padding: Union[int, List[int], Tuple[int, ...], None] = None,
        output_padding: Union[int, List[int], Tuple[int, ...], None] = None,
    ) -> None:
        super().__init__()
        self.spatial_dims = spatial_dims
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.is_transposed = is_transposed
        padding = int((kernel_size - strides + 1) / 2)
        if is_transposed:
            output_padding = int(2 * padding + strides - kernel_size)

        if spatial_dims == 3:
            conv_op = nn.Conv3d
            convt_op = nn.ConvTranspose3d
        elif spatial_dims == 2:
            conv_op = nn.Conv2d
            convt_op = nn.ConvTranspose2d
        else:
            conv_op = nn.Conv1d
            convt_op = nn.ConvTranspose1d

        conv_type = convt_op if is_transposed else conv_op

        conv: nn.Module
        if is_transposed:
            conv = conv_type(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=strides,
                padding=padding,
                output_padding=output_padding,
                groups=groups,
                bias=bias,
                dilation=dilation,
            )
        else:
            conv = conv_type(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=strides,
                padding=padding,
                dilation=dilation,
                groups=groups,
                bias=bias,
            )

        self.add_module("conv", conv)

        if conv_only:
            return
        if act is None and norm is None and dropout is None:
            return
        
        if norm is not None:
            self.add_module("norm", norm(out_channels))
        
        if dropout:
            self.add_module("dropout", nn.Dropout(dropout))

        if act is not None:
            self.add_module("act", get_act(act))
    
    def forward(self, x):
        x = self.conv(x)
        if hasattr(self, "norm"):
            x = self.norm(x)
        if hasattr(self, "dropout"):
            x = self.dropout(x)
        if hasattr(self, "act"):
            x = self.act(x)
        return x
        

def get_act(act):
    """Get activation functions."""

    if act.lower() == "elu":
        return nn.ELU()
    elif act.lower() == "relu":
        return nn.ReLU()
    elif act.lower() == "lrelu":
        return nn.LeakyReLU(negative_slope=0.01,inplace=True)
    elif act.lower() == "swish":
        return nn.SiLU()
    elif act.lower() == "gelu":
        return nn.GELU()
    elif act.lower() == 'prelu':
        return nn.PReLU()
    else:
        raise NotImplementedError("activation function does not exist!")


class UnetResBlock(nn.Module):
    norm_ops = {
        "Instance2d": nn.InstanceNorm2d,
        "BatchNorm2d": nn.BatchNorm2d,
        "Instance3d": nn.InstanceNorm3d,
        "BatchNorm3d": nn.BatchNorm3d,
    }

    """
    A skip-connection based module that can be used for UNet, based on:
    `Automated Design of Deep Learning Methods for Biomedical Image Segmentation <https://arxiv.org/abs/1904.08128>`_.
    `nnU-Net: Self-adapting Framework for U-Net-Based Medical Image Segmentation <https://arxiv.org/abs/1809.10486>`_.

    Args:
        spatial_dims: number of spatial dimensions.
        in_channels: number of input channels.
        out_channels: number of output channels.
        kernel_size: convolution kernel size.
        stride: convolution stride.
        norm_name: feature normalization type and arguments.
        act_name: activation layer type and arguments.
        dropout: dropout probability.

    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]],
        norm_name: str,
        act_name: str = "lrelu",
        dropout: float | None = None,
    ):
        super().__init__()

        if norm_name not in self.norm_ops:
            raise KeyError(
                f"Invalid normalization {norm_name}. "
                "You can use the string Instance2d or BatchNorm2d and change the 2 to a 3."
            )
        
        self.conv1 = ConvolutionBlock(
            spatial_dims,
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            strides=stride,
            dropout=dropout,
            act=None,
            norm=None,
            conv_only=False,
        )
        self.conv2 = ConvolutionBlock(
            spatial_dims,
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            strides=1,
            dropout=dropout,
            act=None,
            norm=None,
            conv_only=False,
        )
        self.lrelu = get_act(act_name)
        self.norm1 = self.norm_ops[norm_name](out_channels)
        self.norm2 = self.norm_ops[norm_name](out_channels)
        self.downsample = in_channels != out_channels
        stride_np = np.atleast_1d(stride)
        if not np.all(stride_np == 1):
            self.downsample = True
        if self.downsample:
            self.conv3 = ConvolutionBlock(
                spatial_dims,
                in_channels,
                out_channels,
                kernel_size=1,
                strides=stride,
                dropout=dropout,
                act=None,
                norm=None,
                conv_only=False,
            )
            self.norm3 = self.norm_ops[norm_name](out_channels)

    def forward(self, inp):
        residual = inp
        out = self.conv1(inp)
        out = self.norm1(out)
        out = self.lrelu(out)
        out = self.conv2(out)
        out = self.norm2(out)
        if hasattr(self, "conv3"):
            residual = self.conv3(residual)
        if hasattr(self, "norm3"):
            residual = self.norm3(residual)
        out += residual
        out = self.lrelu(out)
        return out

class UnetrUpBlock(nn.Module):
    """
    An upsampling module that can be used for UNETR: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        upsample_kernel_size: Union[int, List[int], Tuple[int, ...]],
        norm_name: tuple | str,
    ) -> None:
        """
        Args:
            spatial_dims: number of spatial dimensions.
            in_channels: number of input channels.
            out_channels: number of output channels.
            kernel_size: convolution kernel size.
            upsample_kernel_size: convolution kernel size for transposed convolution layers.
            norm_name: feature normalization type.
        """

        super().__init__()
        upsample_stride = upsample_kernel_size
        self.transp_conv = ConvolutionBlock(
            spatial_dims,
            in_channels,
            out_channels,
            kernel_size=upsample_kernel_size,
            strides=upsample_stride,
            conv_only=True,
            is_transposed=True,
        )

        self.conv_block = UnetResBlock(
            spatial_dims,
            out_channels + out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            norm_name=norm_name,
            )

    def forward(self, inp, skip):
        # number of channels for skip should equals to out_channels
        out = self.transp_conv(inp)
        out = torch.cat((out, skip), dim=1)
        out = self.conv_block(out)
        return out


class UnetrPrUpBlock(nn.Module):
    """
    A projection upsampling module that can be used for UNETR: "Hatamizadeh et al.,
    UNETR: Transformers for 3D Medical Image Segmentation <https://arxiv.org/abs/2103.10504>"
    """

    def __init__(
        self,
        spatial_dims: int,
        in_channels: int,
        out_channels: int,
        num_layer: int,
        kernel_size: Union[int, List[int], Tuple[int, ...]],
        stride: Union[int, List[int], Tuple[int, ...]],
        upsample_kernel_size: Union[int, List[int], Tuple[int, ...]],
        norm_name: tuple | str,
        conv_block: bool = False,
    ) -> None:
        """
        Args:
            spatial_dims: number of spatial dimensions.
            in_channels: number of input channels.
            out_channels: number of output channels.
            num_layer: number of upsampling blocks.
            kernel_size: convolution kernel size.
            stride: convolution stride.
            upsample_kernel_size: convolution kernel size for transposed convolution layers.
            norm_name: feature normalization type and arguments.
            conv_block: bool argument to determine if convolutional block is used.
        """

        super().__init__()

        upsample_stride = upsample_kernel_size
        self.transp_conv_init = ConvolutionBlock(
            spatial_dims,
            in_channels,
            out_channels,
            kernel_size=upsample_kernel_size,
            strides=upsample_stride,
            conv_only=True,
            is_transposed=True,
        )
        if conv_block:
            
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        ConvolutionBlock(
                            spatial_dims,
                            out_channels,
                            out_channels,
                            kernel_size=upsample_kernel_size,
                            strides=upsample_stride,
                            conv_only=True,
                            is_transposed=True,
                        ),
                        UnetResBlock(
                            spatial_dims=spatial_dims,
                            in_channels=out_channels,
                            out_channels=out_channels,
                            kernel_size=kernel_size,
                            stride=stride,
                            norm_name=norm_name,
                        ),
                    )
                    for i in range(num_layer)
                ]
            )
        
        else:
            self.blocks = nn.ModuleList(
                [
                    ConvolutionBlock(
                        spatial_dims,
                        out_channels,
                        out_channels,
                        kernel_size=upsample_kernel_size,
                        strides=upsample_stride,
                        conv_only=True,
                        is_transposed=True,
                    )
                    for i in range(num_layer)
                ]
            )

    def forward(self, x):
        x = self.transp_conv_init(x)
        for blk in self.blocks:
            x = blk(x)
        return x

class SABlock(nn.Module):
    """
    A self-attention block, based on: "Dosovitskiy et al.,
    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>"
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        qkv_bias: bool = False,
        save_attn: bool = False,
        dim_head: int | None = None,
        use_combined_linear = True,
    ) -> None:
        """
        Args:
            hidden_size (int): dimension of hidden layer.
            num_heads (int): number of attention heads.
            dropout_rate (float, optional): fraction of the input units to drop. Defaults to 0.0.
            qkv_bias (bool, optional): bias term for the qkv linear layer. Defaults to False.
            save_attn (bool, optional): to make accessible the attention matrix. Defaults to False.
            dim_head (int, optional): dimension of each head. Defaults to hidden_size // num_heads.
        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise ValueError("hidden size should be divisible by num_heads.")

        if dim_head:
            self.inner_dim = num_heads * dim_head
            self.dim_head = dim_head
        else:
            if hidden_size % num_heads != 0:
                raise ValueError("hidden size should be divisible by num_heads.")
            self.inner_dim = hidden_size
            self.dim_head = hidden_size // num_heads

        self.num_heads = num_heads
        self.hidden_input_size = hidden_size
        self.out_proj = nn.Linear(self.inner_dim, self.hidden_input_size)
        self.qkv: nn.Linear | nn.Identity
        self.to_q: nn.Linear | nn.Identity
        self.to_k: nn.Linear | nn.Identity
        self.to_v: nn.Linear | nn.Identity

        if use_combined_linear:
            self.qkv = nn.Linear(self.hidden_input_size, self.inner_dim * 3, bias=qkv_bias)
            self.to_q = self.to_k = self.to_v = nn.Identity()  # add to enable torchscript
        else:
            self.to_q = nn.Linear(self.hidden_input_size, self.inner_dim, bias=qkv_bias)
            self.to_k = nn.Linear(self.hidden_input_size, self.inner_dim, bias=qkv_bias)
            self.to_v = nn.Linear(self.hidden_input_size, self.inner_dim, bias=qkv_bias)
            self.qkv = nn.Identity()  # add to enable torchscript
        self.drop_output = nn.Dropout(dropout_rate)
        self.drop_weights = nn.Dropout(dropout_rate)
        self.dropout_rate = dropout_rate
        self.scale = self.dim_head**-0.5
        self.save_attn = save_attn
        self.att_mat = torch.Tensor()
        self.use_combined_linear = use_combined_linear


    def forward(self, x):
        """
        Args:
            x (torch.Tensor): input tensor. B x (s_dim_1 * ... * s_dim_n) x C
            B x (s_dim_1 * ... * s_dim_n). Defaults to None.

        Return:
            torch.Tensor: B x (s_dim_1 * ... * s_dim_n) x C
        """
        B, L, C = x.shape
        if self.use_combined_linear:
            output = self.qkv(x).view(B,L,3,self.num_heads,self.dim_head)
            output = torch.permute(output,(2,0,3,1,4))
            q, k, v = output[0], output[1], output[2]
        else:
            q = torch.permute(self.to_q(x).view(B,L,self.num_heads,self.dim_head), (0,2,1,3))
            k = torch.permute(self.to_k(x).view(B,L,self.num_heads,self.dim_head), (0,2,1,3))
            v = torch.permute(self.to_v(x).view(B,L,self.num_heads,self.dim_head), (0,2,1,3))

        att_mat = torch.einsum("blxd,blyd->blxy", q, k) * self.scale
        att_mat = att_mat.softmax(dim=-1)
        if self.save_attn:
            # no gradients and new tensor;
            # https://pytorch.org/docs/stable/generated/torch.Tensor.detach.html
            self.att_mat = att_mat.detach()

        att_mat = self.drop_weights(att_mat)
        x = torch.einsum("bhxy,bhyd->bhxd", att_mat, v)

        x = torch.permute(x, (0,2,3,1)).flatten(2)
        x = self.out_proj(x)
        x = self.drop_output(x)
        return x

class MLPBlock(nn.Module):
    SUPPORTED_DROPOUT_MODE = {"vit", "swin", "vista3d"}
    """
    A multi-layer perceptron block, based on: "Dosovitskiy et al.,
    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>"
    """

    def __init__(
        self, hidden_size: int, mlp_dim: int, dropout_rate: float = 0.0, act: tuple | str = "GELU", dropout_opt="vit"
    ) -> None:
        """
        Args:
            hidden_size: dimension of hidden layer.
            mlp_dim: dimension of feedforward layer. If 0, `hidden_size` will be used.
            dropout_rate: fraction of the input units to drop.
            act: activation type and arguments. Defaults to GELU. Also supports "GEGLU" and others.
            dropout_opt: dropout mode, can be "vit" or "swin".
                "vit" mode uses two dropout instances as implemented in
                https://github.com/google-research/vision_transformer/blob/main/vit_jax/models.py#L87
                "swin" corresponds to one instance as implemented in
                https://github.com/microsoft/Swin-Transformer/blob/main/models/swin_mlp.py#L23
                "vista3d" mode does not use dropout.

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")
        mlp_dim = mlp_dim or hidden_size
        self.linear1 = nn.Linear(hidden_size, mlp_dim)
        self.linear2 = nn.Linear(mlp_dim, hidden_size)
        self.fn = get_act(act)
        self.drop1: nn.Dropout | nn.Identity
        self.drop2: nn.Dropout | nn.Identity

        if dropout_opt == "vit":
            self.drop1 = nn.Dropout(dropout_rate)
            self.drop2 = nn.Dropout(dropout_rate)
        elif dropout_opt == "swin":
            self.drop1 = nn.Dropout(dropout_rate)
            self.drop2 = self.drop1
        elif dropout_opt == "vista3d":
            self.drop1 = nn.Identity()
            self.drop2 = nn.Identity()
        else:
            raise ValueError(f"dropout_mode should be one of {self.SUPPORTED_DROPOUT_MODE}")

    def forward(self, x):
        x = self.fn(self.linear1(x))
        x = self.drop1(x)
        x = self.linear2(x)
        x = self.drop2(x)
        return x



class TransformerBlock(nn.Module):
    """
    A transformer block, based on: "Dosovitskiy et al.,
    An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale <https://arxiv.org/abs/2010.11929>"
    """

    def __init__(
        self,
        hidden_size: int,
        mlp_dim: int,
        num_heads: int,
        dropout_rate: float = 0.0,
        qkv_bias: bool = False,
        save_attn: bool = False,
        use_combined_linear: bool = True,
    ) -> None:
        """
        Args:
            hidden_size (int): dimension of hidden layer.
            mlp_dim (int): dimension of feedforward layer.
            num_heads (int): number of attention heads.
            dropout_rate (float, optional): fraction of the input units to drop. Defaults to 0.0.
            qkv_bias(bool, optional): apply bias term for the qkv linear layer. Defaults to False.
            save_attn (bool, optional): to make accessible the attention matrix. Defaults to False.
            use_combined_linear: whether to use a single linear layer for qkv projection, default to True.

        """

        super().__init__()

        if not (0 <= dropout_rate <= 1):
            raise ValueError("dropout_rate should be between 0 and 1.")

        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size should be divisible by num_heads.")

        self.mlp = MLPBlock(hidden_size, mlp_dim, dropout_rate)
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = SABlock(
            hidden_size,
            num_heads,
            dropout_rate,
            qkv_bias=qkv_bias,
            save_attn=save_attn,
            use_combined_linear=use_combined_linear,
        )
        self.norm2 = nn.LayerNorm(hidden_size)
        

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x