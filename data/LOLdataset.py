import os
import random
import torch
import torch.utils.data as data
import numpy as np
from os import listdir
from os.path import join
from data.util import *


def _list_images(folder):
    return sorted([join(folder, x) for x in listdir(folder) if is_image_file(x)])


class _PairedFolderDataset(data.Dataset):
    def __init__(self, low_dir, high_dir, transform=None):
        super(_PairedFolderDataset, self).__init__()
        self.transform = transform
        self.low_files = _list_images(low_dir)
        self.high_files = _list_images(high_dir)
        if len(self.low_files) != len(self.high_files):
            raise ValueError("low/high image count mismatch: %d vs %d" % (len(self.low_files), len(self.high_files)))

    def __getitem__(self, index):
        im1 = load_img(self.low_files[index])
        im2 = load_img(self.high_files[index])
        _, file1 = os.path.split(self.low_files[index])
        _, file2 = os.path.split(self.high_files[index])
        seed = np.random.randint(random.randint(1, 1000000))
        if self.transform:
            random.seed(seed)
            torch.manual_seed(seed)
            im1 = self.transform(im1)
            random.seed(seed)
            torch.manual_seed(seed)
            im2 = self.transform(im2)
        return im1, im2, file1, file2

    def __len__(self):
        return len(self.low_files)


class LOLDatasetFromFolder(_PairedFolderDataset):
    def __init__(self, data_dir, transform=None):
        super(LOLDatasetFromFolder, self).__init__(join(data_dir, 'low'), join(data_dir, 'high'), transform)


class LOLv2DatasetFromFolder(_PairedFolderDataset):
    def __init__(self, data_dir, transform=None):
        super(LOLv2DatasetFromFolder, self).__init__(join(data_dir, 'Low'), join(data_dir, 'Normal'), transform)


class LOLv2SynDatasetFromFolder(_PairedFolderDataset):
    def __init__(self, data_dir, transform=None):
        super(LOLv2SynDatasetFromFolder, self).__init__(join(data_dir, 'Low'), join(data_dir, 'Normal'), transform)
