import time

import numpy as np
import torch

from client import FedDiCoClient
from model import FedDiCoModel


class FedDiCoServer:
    def __init__(self, args):
        self.global_epochs = args.global_epochs
        self.num_join_clients = max(1, int(args.num_clients * args.join_ratio))
        self.best_test_acc = 0.0
        self.best_round = 0
        self.clients = []
        frozen_params = {}
        backbone = getattr(args, "backbone", None)
        for client_id in range(args.num_clients):
            model = FedDiCoModel(args.dataset, backbone=backbone)
            for name, param in model.named_parameters():
                if not param.requires_grad:
                    module_name, param_name = name.rsplit(".", 1)
                    if name not in frozen_params:
                        frozen_params[name] = torch.nn.Parameter(param.to(args.device), requires_grad=False)
                    model.get_submodule(module_name).register_parameter(param_name, frozen_params[name])
            self.clients.append(FedDiCoClient(args, client_id, model.to(args.device)))

    @torch.no_grad()
    def aggregate_parameters(self, clients):
        total_samples = sum(client.train_samples for client in clients)
        atoms = {}
        for client in clients:
            weight = client.train_samples / total_samples
            for name, param in client.atoms.items():
                weighted_param = param.detach().float() * weight
                if name in atoms:
                    atoms[name] += weighted_param
                else:
                    atoms[name] = weighted_param
        for client in self.clients:
            for name, param in client.atoms.items():
                param.copy_(atoms[name])

    def evaluate(self, round_id):
        stats = [client.test_metrics() for client in self.clients]
        corrects, samples, loss = map(sum, zip(*stats))
        accuracy = corrects / samples
        if accuracy > self.best_test_acc:
            self.best_test_acc = accuracy
            self.best_round = round_id
        print(f"[round {round_id:3d}] accuracy={accuracy:.4f} ({corrects}/{samples}) "
              f"loss={loss / samples:.4f} best={self.best_test_acc:.4f}@{self.best_round} "
              f"elapsed={time.monotonic() - self.started_at:.1f}s")

    def run(self):
        self.started_at = time.monotonic()
        print(f"train samples: {[client.train_samples for client in self.clients]}")
        self.evaluate(0)
        for round_id in range(1, self.global_epochs + 1):
            clients = self.clients
            if self.num_join_clients < len(clients):
                selected = np.random.choice(len(clients), self.num_join_clients, replace=False)
                clients = [clients[index] for index in selected]
            for client in clients:
                client.train()
            self.aggregate_parameters(clients)
            self.evaluate(round_id)
