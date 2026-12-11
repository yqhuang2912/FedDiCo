import io
import os

import numpy as np
from PIL import Image
from torchvision import transforms
from torchvision.datasets.utils import download_url

from dataset.utils import check, prepare_path, save_file, split_data


data_dir = "PACS"
domains = ("art_painting", "cartoon", "photo", "sketch")
raw_url = "https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/data/train-00000-of-00001.parquet"


def generate_PACS(args):
    args.num_clients = len(domains)
    experiment_name, config_path, train_path, test_path = prepare_path(args.base_data_dir, data_dir, args)
    if check(config_path, train_path, test_path, args.num_clients, args.noniid, args.balance, args.partition, args.batch_size, args.alpha):
        return experiment_name

    import pyarrow.parquet as parquet

    root_dir = os.path.join(args.base_data_dir, data_dir, "rawdata")
    raw_file = os.path.join(root_dir, "pacs.parquet")
    download_url(raw_url, root_dir, filename="pacs.parquet")
    transform = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor()])

    table = parquet.read_table(raw_file, columns=["image", "domain", "label"]).to_pydict()
    domain_images = {domain: [] for domain in domains}
    domain_labels = {domain: [] for domain in domains}
    for image, domain, label in zip(table["image"], table["domain"], table["label"]):
        with Image.open(io.BytesIO(image["bytes"])) as sample:
            domain_images[domain].append(transform(sample.convert("RGB")).numpy())
        domain_labels[domain].append(label)

    images = [np.array(domain_images[domain]) for domain in domains]
    labels = [np.array(domain_labels[domain]) for domain in domains]
    statistic = [[(int(label), int(count)) for label, count in zip(*np.unique(client_labels, return_counts=True))]
                 for client_labels in labels]
    num_classes = max(map(len, statistic))
    print(f"Number of classes: {num_classes}")

    train_data, test_data = split_data(images, labels, args.train_ratio)
    save_file(config_path, train_path, test_path, train_data, test_data, args.num_clients, num_classes,
              statistic, args.noniid, args.balance, args.partition, args.batch_size, args.alpha)
    return experiment_name
