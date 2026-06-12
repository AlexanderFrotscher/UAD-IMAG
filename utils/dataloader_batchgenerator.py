__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"


import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from batchgenerators.dataloading.data_loader import DataLoader
from batchgenerators.transforms.abstract_transforms import AbstractTransform
from batchgenerators.dataloading.multi_threaded_augmenter import MultiThreadedAugmenter


class DataLoader2D(DataLoader):
    def __init__(
        self,
        dataset,
        batch_size,
        data_type,
        num_threads_in_multithreaded=0,
        seed_for_shuffle=1234,
        return_incomplete=False,
        shuffle=True,
        infinite=True,
    ):
        self.df = pd.read_csv(dataset)
        self.df = self.df.replace(r"^\s*$", np.nan, regex=True)
        self.data_type = data_type
        super().__init__(
            self.df,
            batch_size,
            num_threads_in_multithreaded,
            seed_for_shuffle,
            return_incomplete,
            shuffle,
            infinite,
        )
        self.indices = list(range(len(self.df)))

    def load_subject(self, idx):
        img_path = self.df.loc[idx, self.df.columns[0]]
        my_mean = self.df.loc[idx, self.df.columns[1]]
        my_var = self.df.loc[idx, self.df.columns[2]]
        my_slice = self.df.loc[idx, self.df.columns[3]]
        img = np.asanyarray(
            nib.load(img_path).dataobj[:, :, my_slice], dtype=np.float32
        )
        img = (img - my_mean) / my_var
        mask_path = Path(img_path).name
        mask_path = mask_path.split(f"_{self.data_type}")[0]
        mask_path = f"{mask_path}_seg-anomaly_mask.nii.gz"
        mask_path = f"{Path(img_path).parent}/{mask_path}"
        try:
            mask = np.asanyarray(nib.load(mask_path).dataobj[:, :, my_slice], dtype=np.float32)
            mask[mask > 0.5] = 1
            mask[mask < 1] = 0
        except FileNotFoundError:
            mask = np.zeros((img.shape[0], img.shape[1]))
            mask = mask.astype(np.bool)
        return img, mask

    def get_indices(self):
        # if self.infinite, this is easy --> we need to override this to not get the same sample in a batch
        if self.infinite:
            return np.random.choice(
                self.indices,
                self.batch_size,
                replace=False,
                p=self.sampling_probabilities,
            )

        if self.last_reached:
            self.reset()
            raise StopIteration

        if not self.was_initialized:
            self.reset()

        indices = []

        for b in range(self.batch_size):
            if self.current_position < len(self.indices):
                indices.append(self.indices[self.current_position])

                self.current_position += 1
            else:
                self.last_reached = True
                break

        if len(indices) > 0 and ((not self.last_reached) or self.return_incomplete):
            self.current_position += (
                self.number_of_threads_in_multithreaded - 1
            ) * self.batch_size
            return indices
        else:
            self.reset()
            raise StopIteration

    def generate_train_batch(self):
        # DataLoader has its own methods for selecting what patients to use next, see its Documentation
        idx = self.get_indices()
        # initialize empty array for images
        images = []
        masks = []

        # iterate over idx and include them in the batch, also crop while loading for lazy loading
        for i in idx:
            img, mask = self.load_subject(i)
            images.append(img[None])
            masks.append(mask[None])
        images = np.stack(images, axis=0)
        masks = np.stack(masks, axis=0)

        return {"data": images, "seg": masks}


class MRIEval(DataLoader):
    def __init__(
        self,
        dataset,
        batch_size,
        num_threads_in_multithreaded=1,
        seed_for_shuffle=1234,
        return_incomplete=True,
        shuffle=False,
        infinite=False,
    ):
        self.df = pd.read_csv(dataset)
        super().__init__(
            self.df,
            batch_size,
            num_threads_in_multithreaded,
            seed_for_shuffle,
            return_incomplete,
            shuffle,
            infinite,
        )
        self.indices = list(range(len(self.df)))

    def load_subject(self, idx):
        img_path = self.df.loc[idx, self.df.columns[0]]
        img = np.asanyarray(nib.load(img_path).dataobj, dtype=np.float32)
        data_type = img_path.split("_")[-1]
        mask_path = Path(img_path).name
        mask_path = mask_path.split(f"_{data_type}")[0]
        mask_path = f"{mask_path}_seg-anomaly_mask.nii.gz"
        mask_path = f"{Path(img_path).parent}/{mask_path}"
        try:
            mask = np.array(nib.load(mask_path).dataobj, dtype=np.float32)
            mask[mask > 0.5] = 1  
            mask[mask < 1] = 0
            mask = mask.astype(np.bool_)
        except FileNotFoundError:
            mask = np.zeros(img.shape)
            mask = mask.astype(np.bool_)
        return img[None], mask[None]

    def generate_train_batch(self):
        # DataLoader has its own methods for selecting what patients to use next, see its Documentation
        idx = self.get_indices()
        # initialize empty array for images
        images = []
        masks = []

        # iterate over idx and include them in the batch
        for i in idx:
            img, mask = self.load_subject(i)
            images.append(img)
            masks.append(mask)
        images = np.stack(images, axis=0)
        masks = np.stack(masks, axis=0)

        return {"data": images, "seg": masks}

class CreateBrainMask(AbstractTransform):
    def __init__(self, data_key="data", output_key="mask"):
        self.data_key = data_key
        self.output_key = output_key

    def __call__(self, **data_dict):
        data_dict[self.output_key] = []
        for b in range(len(data_dict[self.data_key])):
            brain = data_dict[self.data_key][b]
            mask = np.copy(brain)
            mask[mask > 0] = 1
            mask = mask[0,None]
            mask = mask.astype(np.bool_)
            data_dict[self.output_key].append(mask)
        data_dict[self.output_key] = np.stack(data_dict[self.output_key])
        return data_dict

class NormalizeInside(AbstractTransform):
    def __init__(self, data_key="data", output_key="data", per_channel = True, nonzero = True):
        self.data_key = data_key
        self.output_key = output_key
        self.per_channel = per_channel
        self.nonzero = nonzero

    def __call__(self, **data_dict):
        data = data_dict[self.data_key]
        data_normalized = np.zeros(data.shape, dtype=data.dtype)
        for b in range(data.shape[0]):
            if self.per_channel:
                for c in range(data.shape[1]):
                    if self.nonzero:
                        slices = data[b,c] != 0
                        masked_img = data[b,c][slices]
                    else:
                        slices = None
                        masked_img = data[b,c]

                    mean = masked_img.mean()
                    std = masked_img.std()
                    if slices is not None:
                        data_normalized[b, c][slices] = (masked_img - mean) / std
                    else:
                        data_normalized[b, c] = (data[b, c] - mean) / std
            else:
                if self.nonzero:
                    slices = data[b] != 0
                    masked_img = data[b][slices]
                else:
                    slices = None
                    masked_img = data[b]
                mean = masked_img.mean()
                std = masked_img.std()
                if slices is not None:
                    data_normalized[b][slices] = (masked_img - mean) / std
                else:
                    data_normalized[b] = (data[b] - mean) / std
        data_dict[self.output_key] = data_normalized
        return data_dict

def MRI_Loader(conf, my_transforms):
    num_workers = os.cpu_count()
    num_workers = min(num_workers, conf.data.workers)
    dataloader = DataLoader2D(
        conf.data.dataset, conf.data.batch_size, conf.data.data_type)
    tr_gen = MultiThreadedAugmenter(
        dataloader,
        my_transforms,
        num_processes=num_workers,
        num_cached_per_queue=3,
    )
    return tr_gen
