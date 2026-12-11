from dataset.generate_Cifar10 import generate_Cifar10
from dataset.generate_Cifar100 import generate_Cifar100
from dataset.generate_PACS import generate_PACS
from dataset.generate_TinyImageNet import generate_TinyImageNet


def generate_dataset(args):
    return {
        "Cifar10": generate_Cifar10,
        "Cifar100": generate_Cifar100,
        "TinyImageNet": generate_TinyImageNet,
        "PACS": generate_PACS,
    }[args.dataset](args)
