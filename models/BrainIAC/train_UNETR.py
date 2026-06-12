__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"

import logging
import os
from pathlib import Path

import torch
import torch.nn as nn
from accelerate import Accelerator
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.spatial_transforms import ResizeTransform
from batchgenerators.transforms.utility_transforms import NumpyToTensor
from torch import optim
from tqdm import tqdm
from UNETR import UNETR
from ViT import ViT

import wandb
from conf import UNETR_config as config
from models.UNet.losses import DC_and_CE_loss
from utils.dataloader_batchgenerator import MRIEval, NormalizeInside
from utils.helpers import make_dicts

logging.basicConfig(format="%(message)s", level=logging.INFO)


def train(conf):
    project_path = Path(os.path.dirname(__file__))
    project_path = os.fspath(project_path.parent.parent)
    torch.manual_seed(conf.seed)
    make_dicts(project_path, conf.training.run_name)
    accelerator = Accelerator()
    device = accelerator.device
    transform = Compose(
        [
            NormalizeInside(),
            ResizeTransform(
                (conf.data.image_size, conf.data.image_size, conf.data.image_size)
            ),
            NumpyToTensor(keys="data", cast_to="float"),
            NumpyToTensor(keys="seg", cast_to="long")
        ]
    )
    tmp_load = MRIEval(
        conf.data.dataset,
        conf.data.batch_size,
        0,
        shuffle=True,
        infinite=True,
        return_incomplete=False,
    )
    dataloader = MultiThreadedAugmenter(
        tmp_load,
        transform,
        num_processes=conf.data.workers,
        num_cached_per_queue=3,
    )

    backbone_vit = ViT(
        in_channels=conf.data.num_channels,
        img_size=(conf.data.image_size,conf.data.image_size,conf.data.image_size),
        patch_size=(16, 16, 16),
        hidden_size=768,
        mlp_dim=3072,
        num_layers=12,
        num_heads=12,
        save_attn=False,
    )
    # Load SimCLR weights
    ckpt = torch.load(conf.model.simclr_ckpt_path, map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    backbone_state_dict = {
        k[9:]: v for k, v in state_dict.items() if k.startswith("backbone.")
    }
    backbone_vit.load_state_dict(backbone_state_dict, strict=True)
    # UNETR decoder
    model = UNETR(
        in_channels=conf.data.num_channels,
        out_channels=conf.model.num_classes,
        img_size=(conf.data.image_size,conf.data.image_size,conf.data.image_size),
        feature_size=16,
        hidden_size=768,
        mlp_dim=3072,
        num_heads=12,
        norm_name="Instance3d",
        dropout_rate=0.0,
    )

    # Transfer ViT weights to UNETR encoder
    model.vit.load_state_dict(backbone_vit.state_dict(), strict=True)
    if conf.model.vit_freeze:
        for param in model.vit.parameters():
            param.requires_grad = False
        print("ViT backbone weights frozen!!")

    model = accelerator.prepare(model)  # needs to be called individually for FSDP
    # model = torch.compile(model, mode="reduce-overhead")

    optimizer = optim.AdamW(model.parameters(), lr=conf.optim.lr)
    optimizer, dataloader = accelerator.prepare(optimizer, dataloader)

    start_step = 1
    my_loss = DC_and_CE_loss(conf.training.dice_kwargs, conf.training.ce_kwargs)

    if conf.accelerator.train_continue:
        accelerator.load_state(
            f"{project_path}/checkpoints/{conf.training.run_name}/checkpoint_{conf.accelerator.checkpoint}"
        )
        if type(model) in (
            nn.parallel.DataParallel,
            nn.parallel.DistributedDataParallel,
        ):
            start_step = model.module.step.int().item() + 1
        else:
            start_step = model.step.int().item() + 1

    end_step = start_step + conf.training.n_iters

    for step in tqdm(range(start_step, end_step), position=0):
        data_dict = next(dataloader)

        images = data_dict["data"].to(accelerator.device)
        labels = data_dict["seg"].to(accelerator.device)

        # Execute one training step
        prediction = model(images)
        loss = my_loss(prediction, labels)
        optimizer.zero_grad()
        accelerator.backward(loss)
        optimizer.step()
        if step % conf.training.log_freq == 0 and accelerator.is_main_process:
            logging.info(" step: %d, training_loss: %.4f" % (step, loss.item()))
            wandb.log({"Loss": loss.item()}, step=step)

        if (
            step != start_step
            and accelerator.is_main_process
            and step % conf.training.snapshot_freq == 0
            or step == conf.training.n_iters
        ):
            save_step = step // conf.training.snapshot_freq
            if type(model) in (
                nn.parallel.DataParallel,
                nn.parallel.DistributedDataParallel,
            ):
                model.module.update_step(step, device)
            else:
                model.update_step(step, device)
            accelerator.save_state(
                f"{project_path}/checkpoints/{conf.training.run_name}/checkpoint_{save_step}"
            )


def main():
    torch.backends.cudnn.benchmark = (
        True  # additional speed up if input size does not change
    )
    conf = config.get_config()
    wandb.init(entity="", project=conf.training.run_name)

    train(conf)


if __name__ == "__main__":
    main()
