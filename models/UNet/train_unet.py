__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"

import logging
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from accelerate import Accelerator
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.color_transforms import (
    BrightnessMultiplicativeTransform,
    ContrastAugmentationTransform,
    GammaTransform,
)
from batchgenerators.transforms.noise_transforms import (
    GaussianBlurTransform,
    GaussianNoiseTransform,
)
from batchgenerators.transforms.resample_transforms import (
    SimulateLowResolutionTransform,
)
from batchgenerators.transforms.spatial_transforms import SpatialTransform_2
from batchgenerators.transforms.utility_transforms import NumpyToTensor
from losses import DC_and_CE_loss
from torch import optim
from tqdm import tqdm
from unet import ResidualEncoderUNet

import wandb
from conf import UNet_config as config
from utils.dataloader_batchgenerator import MRI_Loader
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
            SpatialTransform_2(
                (conf.data.image_size, conf.data.image_size),
                patch_center_dist_from_border=0,
                do_elastic_deform=False,
                random_crop=False,
                p_scale_per_sample=0.2,
                scale=(0.7, 1.4),
                angle_x=(-180.0 / 360 * 2.0 * np.pi, 180.0 / 360 * 2.0 * np.pi),
                angle_y=(-180.0 / 360 * 2.0 * np.pi, 180.0 / 360 * 2.0 * np.pi),
                angle_z=(-180.0 / 360 * 2.0 * np.pi, 180.0 / 360 * 2.0 * np.pi),
                p_rot_per_sample=0.2
            ),
            GaussianNoiseTransform(p_per_sample=0.1),
            GaussianBlurTransform(blur_sigma=(0.5, 1), p_per_sample=0.2),
            BrightnessMultiplicativeTransform((0.75, 1.25), p_per_sample=0.15),
            ContrastAugmentationTransform(p_per_sample=0.15),
            SimulateLowResolutionTransform(p_per_sample=0.25),
            GammaTransform(
                (0.7, 1.5), invert_image=True, p_per_sample=0.1, retain_stats=True
            ),
            GammaTransform(
                (0.7, 1.5), invert_image=False, p_per_sample=0.3, retain_stats=True
            ),
            NumpyToTensor(keys="data", cast_to="float"),
            NumpyToTensor(keys="seg", cast_to="long"),
        ]
    )
    dataloader = MRI_Loader(conf, transform)

    model = ResidualEncoderUNet(conf)
    model.initialize(model)
    model = accelerator.prepare(model)  # needs to be called individually for FSDP
    # model = torch.compile(model, mode="reduce-overhead")
    model.train()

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
