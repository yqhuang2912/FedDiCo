import argparse
import random

import numpy as np
import torch

from dataset.dataset import generate_dataset
from model import BACKBONES
from server import FedDiCoServer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0, help="Random seed for the first trial")
    parser.add_argument("--num_trials", type=int, default=1, help="Number of trials")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate for both Adam optimizers")
    parser.add_argument("--batch_size", type=int, default=100, help="Batch size")
    parser.add_argument("--local_epochs", type=int, default=1, help="Local epochs per training phase")
    parser.add_argument("--global_epochs", type=int, default=50, help="Number of federated rounds")
    parser.add_argument("--join_ratio", type=float, default=1.0, help="Fraction of clients trained each round")
    parser.add_argument("--dataset", default="Cifar10", choices=["Cifar10", "Cifar100", "TinyImageNet", "PACS"])
    parser.add_argument("--backbone", help="timm ViT backbone, defaults to the dataset's backbone")
    parser.add_argument("--base_data_dir", default="./data", help="Base directory for datasets")
    parser.add_argument("--num_clients", type=int, default=20, help="Number of clients")
    parser.add_argument("--partition", default="dir", choices=["pat", "dir", "exdir"])
    parser.add_argument("--alpha", type=float, default=0.1, help="Dirichlet concentration")
    parser.add_argument("--train_ratio", type=float, default=0.75, help="Fraction of each client's samples used for training")
    args = parser.parse_args()
    if args.backbone is None:
        args.backbone = BACKBONES[args.dataset]

    args.device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    args.noniid = True
    args.balance = True
    np.random.seed(0)
    torch.manual_seed(0)
    random.seed(0)
    args.experiment_name = generate_dataset(args)

    torch.set_float32_matmul_precision("high")
    best_accs = []
    for seed in range(args.seed, args.seed + args.num_trials):
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        print(f"{args.dataset} {args.experiment_name} | {args.backbone} | seed={seed} | device={args.device}")
        server = FedDiCoServer(args)
        server.run()
        best_accs.append(server.best_test_acc)
        del server

    print(f"test accuracy: {np.mean(best_accs):.4f} ± {np.std(best_accs):.4f}")
    print(f"max test accuracy: {np.max(best_accs):.4f}")


if __name__ == "__main__":
    main()
