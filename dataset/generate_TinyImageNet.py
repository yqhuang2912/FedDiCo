import os

import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import ImageFolder
from torchvision.datasets.utils import download_and_extract_archive

from dataset.utils import check, prepare_path, save_file, separate_data, split_data


data_dir = "TinyImageNet"


def generate_TinyImageNet(args):
    experiment_name, config_path, train_path, test_path = prepare_path(args.base_data_dir, data_dir, args)
    if check(config_path, train_path, test_path, args.num_clients, args.noniid, args.balance, args.partition, args.batch_size, args.alpha):
        return experiment_name

    root_dir = os.path.join(args.base_data_dir, data_dir, "rawdata")
    dataset_path = os.path.join(root_dir, "tiny-imagenet-200", "train")
    if not os.path.isdir(dataset_path):
        download_and_extract_archive("https://cs231n.stanford.edu/tiny-imagenet-200.zip", root_dir,
                                     md5="90528d7ca1a48142e341f4ef8d21d0de", remove_finished=True)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    trainset = ImageFolder(dataset_path, transform=transform)
    trainloader = torch.utils.data.DataLoader(trainset, batch_size=len(trainset), shuffle=False)
    dataset_image, dataset_label = next(iter(trainloader))
    dataset_image, dataset_label = dataset_image.numpy(), dataset_label.numpy()
    num_classes = len(trainset.classes)
    print(f"Number of classes: {num_classes}")

    images, labels, statistic = separate_data((dataset_image, dataset_label), args.num_clients, num_classes,
                                              args.noniid, args.balance, args.partition, args.batch_size,
                                              args.train_ratio, args.alpha, class_per_client=20)
    del dataset_image, dataset_label
    train_data, test_data = split_data(images, labels, args.train_ratio)
    save_file(config_path, train_path, test_path, train_data, test_data, args.num_clients, num_classes,
              statistic, args.noniid, args.balance, args.partition, args.batch_size, args.alpha)
    return experiment_name
