__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"


import logging
import itertools

import ml_collections
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from utils.dataloaders import MRI_Volume

logging.basicConfig(format="%(message)s", level=logging.INFO)


def check_3D(input_tensor):
    # Initialize variables to keep track of the maximum height and width
    max_h, max_w, max_d = 0, 0, 0

    # List to hold the resulting tensors for each batch and channel
    for sample in input_tensor:
        nonzero = sample.nonzero()
        indicies = torch.zeros((3, 2), dtype=int)
        for j in range(nonzero.shape[1]):
            indicies[j, 0] = nonzero[:, j].min()
            indicies[j, 1] = nonzero[:, j].max()

        sample = sample[
            indicies[0, 0] : indicies[0, 1] + 1,
            indicies[1, 0] : indicies[1, 1] + 1,
            indicies[2, 0] : indicies[2, 1] + 1,
        ]
        # Update the maximum height and width
        max_h = max(max_h, sample.shape[1])
        max_w = max(max_w, sample.shape[2])
        max_d = max(max_d, sample.shape[0])

    return max_h, max_w, max_d



def map_label_to_hemi(data, in_label, left_label, right_label):
    nx = data.shape[0]
    mid_x = nx // 2
    # Make a copy and remap
    out = data.copy()
    mask = (data == in_label)
    # create boolean arrays of voxel x indices
    # Note: numpy broadcasting: indices[0] corresponds to x axis
    xs = np.arange(nx)
    xs = xs[:, None, None]  # reshape for broadcasting over y,z
    left_mask = mask & (xs < mid_x)
    right_mask = mask & (xs >= mid_x)
    out[left_mask] = left_label
    out[right_mask] = right_label
    return out

def map_aseg_to_label(data):
    dict_labels = {30: (0, 0),
                   62: (0, 0),
                   72: (0, 0),
                   77: (2, 41),
                   80: (2, 41),
                   85: (2, 41),
                   251:(2, 41),
                   252:(2, 41),
                   253:(2, 41),
                   254:(2, 41),
                   255:(2, 41),}
    for key, value in dict_labels.items():
        data = map_label_to_hemi(data,key,value[0],value[1])
    return data



def main():
    config = ml_collections.ConfigDict()
    config.data = data = ml_collections.ConfigDict()
    data.dataset = "/work/afrotscher/TSVs/UNet-BraTS_T2w.csv"
    data.batch_size = 1
    data.workers = 1
    data.data_type = "T1w"
    df = pd.read_csv(config.data.dataset)
    dataloader = MRI_Volume(config)
    pbar = tqdm(dataloader)
    check_data = False
    mean_std = True
    check_seg = False
    percentiles = [25, 50, 75]
    global_slices = pd.DataFrame({'Path': [], 'Slice': [], 'mean': [], 'std': []})

    with torch.no_grad():
        my_volume = []
        my_labels = []
        if check_data:
            coordinate_x = []
            coordinate_y = []
            coordinate_z = []
            for i, (image, label) in enumerate(pbar):
                print(f"\n{df.loc[i, df.columns[0]]}")
                x, y, z = check_3D(image[:,:,0])
                coordinate_x.append(x)
                coordinate_y.append(y)
                coordinate_z.append(z)
            print(np.asarray(coordinate_x).max())
            print(np.asarray(coordinate_y).max())
            print(np.asarray(coordinate_z).max())

        elif check_seg:
            complete = []
            for i, (image, label) in enumerate(pbar):
                image = image[0,:,0].numpy()
                label = label[0].numpy()
                image = np.transpose(image, (1, 2, 0))
                label = np.transpose(label, (1, 2, 0))
                x, y, z = np.where(image == 0)
                label[x, y, z] = 0
                logging.info(f"\n{df.loc[i, df.columns[0]]}")
                my_mask = map_aseg_to_label(label)
                logging.info(my_mask.max())
                unique, counts = np.unique(my_mask, return_counts=True)
                logging.info(unique)
                logging.info(len(unique))
                complete.append(len(unique))
            logging.info(np.asarray(complete).max())
        
        elif mean_std:
            assert config.data.batch_size == 1
            #n = 0
            #my_mean = torch.zeros(1)
            #M2 = torch.zeros(1)
            #means = []
            #stds = []
            for i, (image, label) in enumerate(pbar):
                slices = []
                b = image.size(0)
                batch = image.view(image.size(0), -1)
                #means.extend(batch.mean(dim=1).cpu().tolist())
                my_mean = batch.mean(dim=1).cpu().item()
                #stds.extend(torch.sqrt(batch.var(dim=1)).cpu().tolist())
                my_std = torch.sqrt(batch.var(dim=1)).cpu().item()
                lesion_sample = False
                if 1 in label:
                    lesion_sample = True
                for j in range(image.shape[1]):
                    my_slice = image[0, j, 0, :, :]
                    my_mask = label[0,j,:,:]
                    if (torch.count_nonzero(my_slice)):
                        if lesion_sample:
                            if 1 in my_mask:
                                slices.append(j)
                        else:
                            slices.append(j)
                subject = [df.loc[i, df.columns[0]]]
                merged = pd.DataFrame(list(itertools.product(subject, slices)))
                merged['mean'] = my_mean
                merged['std'] = my_std
                merged = merged.rename(columns={0: "Path", 1: "Slice"})
                global_slices = pd.concat([global_slices,merged],axis=0)
                """
                for k in range(len(batch)):
                    sample = batch[k]
                    q1 = torch.quantile(sample,0.02)
                    q99 = torch.quantile(sample,0.98)
                    batch[k] = torch.clamp(batch[k],min=q1,max=q99)
                batch_mean = batch.mean()
                batch_var  = batch.var(unbiased=False)
                new_n = n + b

                # Update mean
                delta = batch_mean - my_mean
                my_mean += delta * (b / new_n)

                # Update M2 (sum of squared deviations)
                M2 += batch_var * b + delta**2 * n * b / new_n

                n = new_n
                """
            #var = M2 / (n - 1)
            #my_std = torch.sqrt(var)
            #print(my_mean.item())
            #print(my_std.item())
            #df['mean'] = means
            #df['std'] = stds
            #df.to_csv("my_data_and_lesion_T2w-MSTD.csv",index=False)
            global_slices.to_csv("/work/afrotscher/TSVs/my_slices_UNet-BraTS_T2w.csv", index=False)
            

            

        else:
            for i, (image, label) in enumerate(pbar):
                my_labels.append(torch.sum(label))
                my_volume.append(df.loc[i, df.columns[0]])
            values = torch.tensor([t.item() for t in my_labels])
            values = values.float()
            percentile_values = torch.quantile(
                values, torch.tensor([p / 100.0 for p in percentiles])
            )
            p25, p50, p75 = percentile_values

            lower_mask = values <= p25
            middle_mask = (values > p25) & (values <= p50)
            upper_mask = (values > p50) & (values <= p75)
            top_mask = values > p75

            lower = [s for i, s in enumerate(my_volume) if lower_mask[i]]
            middle = [s for i, s in enumerate(my_volume) if middle_mask[i]]
            upper = [s for i, s in enumerate(my_volume) if upper_mask[i]]
            top = [s for i, s in enumerate(my_volume) if top_mask[i]]

            with open("ATLAS_lower.csv", "w") as f:
                for line in lower:
                    f.write(f"{line}\n")
            with open("ATLAS_middle.csv", "w") as f:
                for line in middle:
                    f.write(f"{line}\n")
            with open("ATLAS_upper.csv", "w") as f:
                for line in upper:
                    f.write(f"{line}\n")
            with open("ATLAS_top.csv", "w") as f:
                for line in top:
                    f.write(f"{line}\n")


if __name__ == "__main__":
    main()
