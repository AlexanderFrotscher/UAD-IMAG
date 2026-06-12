__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"


import os
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.crop_and_pad_transforms import CenterCropTransform
from batchgenerators.transforms.sample_normalization_transforms import (
    ZeroMeanUnitVarianceTransform,
)
from batchgenerators.transforms.utility_transforms import NumpyToTensor
from tqdm import tqdm
from unet import ResidualEncoderUNet

from conf import UNet_eval as config
from utils.dataloader_batchgenerator import MRIEval, CreateBrainMask
from utils.evaluation import evaluate


def main():
    project_path = Path(os.path.dirname(__file__))
    project_path = os.fspath(project_path.parent.parent)
    conf = config.get_config()
    torch.manual_seed(conf.seed)
    accelerator = Accelerator()
    device = accelerator.device
    transform = Compose(
        [
            CreateBrainMask(),
            ZeroMeanUnitVarianceTransform(),
            CenterCropTransform((conf.data.image_size,conf.data.image_size,155)),
            CenterCropTransform((conf.data.image_size,conf.data.image_size,155),data_key='mask',label_key=''),
            NumpyToTensor(keys="data", cast_to="float"),
            NumpyToTensor(keys="seg", cast_to="bool"),
            NumpyToTensor(keys="mask", cast_to="bool")
        ]
    )

    dataloader = MRIEval(conf.data.dataset, conf.data.batch_size)

    model = ResidualEncoderUNet(conf)
    model = accelerator.prepare(model)  # needs to be called individually for FSDP
    # model = torch.compile(model, mode="reduce-overhead")

    dataloader = accelerator.prepare(dataloader)
    accelerator.load_state(
        f"{project_path}/checkpoints/{conf.eval.run_name}/checkpoint_{conf.accelerator.checkpoint}"
    )
    model.eval()
    num_batches = int(np.ceil(len(dataloader.indices) / dataloader.batch_size))
    pbar = tqdm(dataloader, total=num_batches)

    with torch.no_grad():
        my_volume = []
        my_labels = []
        for data_dict in pbar:
            data_dict = transform(**data_dict)
            image = data_dict["data"].to(device)
            label = data_dict["seg"].to(device)
            image = torch.permute(image, (0, 4, 1, 2, 3))
            label = label[:,0]
            label = torch.permute(label, (0, 3, 1, 2))
            num_volumes = image.shape[0]
            num_slices = image.shape[1]
            if conf.eval.data_is_healthy:
                label = data_dict["mask"].to(device)
                label = label[:,0]
                label = torch.permute(label, (0, 3, 1, 2))
                label = ~label
            if conf.eval.slice:
                index = torch.argmax(torch.sum(label, (2, 3)), dim=1)
                image = image[torch.arange(num_volumes), index]
                label = label[torch.arange(num_volumes), index]
                num_slices = image.shape[0] // num_volumes
                image = image[None]
                label = label[:, None]
            image = image.flatten(0, 1)
            split = torch.split(image, conf.eval.split_size)
            preds = []
            for my_tensor in split:
                pred = model(my_tensor)
                #pred = torch.softmax(pred, dim=1)
                # pred = torch.argmax(pred, dim=1, keepdim=True)
                pred = pred[:, 1:] # just get the probability of the anomaly class for UAD evaluation
                preds.append(pred)

            preds = torch.cat(preds, dim=0)

            preds = preds.view(
                num_volumes,
                num_slices,
                pred.shape[1],
                pred.shape[2],
                pred.shape[3],
            )

            preds = torch.permute(preds, (0, 2, 3, 4, 1))
            label = torch.permute(label, (0, 2, 3, 1))
            preds, label = accelerator.gather_for_metrics((preds, label))
            my_labels.append(label.to("cpu"))
            my_volume.append(preds.to("cpu"))

        if accelerator.is_main_process:
            evaluate(conf, my_volume, my_labels, project_path)


if __name__ == "__main__":
    main()
