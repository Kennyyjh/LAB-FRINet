from torchvision.transforms import Compose, ToTensor, RandomCrop, RandomHorizontalFlip, RandomVerticalFlip
from data.LOLdataset import *


def transform1(size=256):
    return Compose([
        RandomCrop((size, size)),
        RandomHorizontalFlip(),
        RandomVerticalFlip(),
        ToTensor(),
    ])


def get_lol_training_set(data_dir, size):
    return LOLDatasetFromFolder(data_dir, transform=transform1(size))


def get_lol_v2_training_set(data_dir, size):
    return LOLv2DatasetFromFolder(data_dir, transform=transform1(size))


def get_lol_v2_syn_training_set(data_dir, size):
    return LOLv2SynDatasetFromFolder(data_dir, transform=transform1(size))


def get_lol_custom_training(root_dir, size):
    return LOLDatasetFromFolder(root_dir + '/train', transform=transform1(size))
