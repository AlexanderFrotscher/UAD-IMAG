__author__ = "Alexander Frotscher"
__email__ = "alexander.frotscher@student.uni-tuebingen.de"


import torch
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
from torchvision.transforms import v2
from utils.dataloaders import LMDBDataset


def main():
    with torch.no_grad():
        transform = v2.Compose([v2.CenterCrop((224,224))])
        dataset = LMDBDataset("", 1)
        batch_size = dataset.__len__()
        dataloader = DataLoader(dataset, batch_size, shuffle=True)
        my_iter = iter(dataloader)
        images = next(my_iter)
        images = transform(images)
        images = images.flatten()
        images = images[images.nonzero()]
        images = images.numpy()
        kmeans = KMeans(n_clusters=5, random_state=0, n_init="auto").fit(images)
        print(kmeans.cluster_centers_)


if __name__ == "__main__":
    main()
