__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"


import os
from pathlib import Path

import numpy as np
import torch
from accelerate import Accelerator
from batchgenerators.augmentations.crop_and_pad_augmentations import center_crop
from batchgenerators.transforms.abstract_transforms import Compose
from batchgenerators.transforms.crop_and_pad_transforms import CenterCropTransform
from batchgenerators.transforms.spatial_transforms import ResizeTransform
from batchgenerators.transforms.utility_transforms import NumpyToTensor
from tqdm import tqdm
from UNETR import UNETR

from conf import UNETR_eval as config
from utils.dataloader_batchgenerator import MRIEval, CreateBrainMask, NormalizeInside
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
            NormalizeInside(output_key="data_norm"),
            ResizeTransform(
                (conf.data.image_size, conf.data.image_size, conf.data.image_size),
                data_key="data_norm",
                label_key="",
            ),
            CenterCropTransform((224, 224, 155)),
            CenterCropTransform((224, 224, 155), data_key="mask", label_key=""),
            NumpyToTensor(keys="data_norm", cast_to="float"),
            NumpyToTensor(keys="data", cast_to="float"),
            NumpyToTensor(keys="seg", cast_to="bool"),
            NumpyToTensor(keys="mask", cast_to="bool"),
        ]
    )

    dataloader = MRIEval(conf.data.dataset, conf.data.batch_size)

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
            image = data_dict["data_norm"].to(device)
            label = data_dict["seg"].to(device)
            label = label[:, 0]
            if conf.eval.data_is_healthy:
                label = data_dict["mask"].to(device)
                label = label[:, 0]
                label = ~label
            pred = model(image)
            #pred = torch.softmax(pred, dim=1)
            #pred = torch.argmax(pred, dim=1, keepdim=True)
            pred = pred[:, 1:] # just get the probability of the anomaly class for UAD evaluation
            anomaly_map = torch.nn.functional.interpolate(pred,size=(240,240,155),mode='trilinear',align_corners=False).cpu().numpy()
            anomaly_map, _ = center_crop(anomaly_map, (224, 224, 155))
            
            anomaly_map = torch.from_numpy(anomaly_map)
            anomaly_map, label = accelerator.gather_for_metrics((anomaly_map, label))
            my_labels.append(label.to("cpu"))
            my_volume.append(anomaly_map.to("cpu"))

        if accelerator.is_main_process:
            evaluate(conf, my_volume, my_labels, project_path)


if __name__ == "__main__":
    main()
