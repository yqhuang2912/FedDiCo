import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset.utils import read_client_data


class FedDiCoClient:
    def __init__(self, args, client_id, model):
        self.device = args.device
        self.local_epochs = args.local_epochs
        self.model = model
        self.cls_loss = nn.CrossEntropyLoss().to(self.device)
        self.atoms = {
            name: param for name, param in model.named_parameters()
            if name.endswith(("lora_A", "lora_B"))
        }
        self.private_params = [
            param for name, param in model.named_parameters()
            if name.endswith("coeff") or name.startswith("head.")
        ]
        self.opt_route = torch.optim.Adam(self.private_params, lr=args.lr)
        self.opt = torch.optim.Adam(self.atoms.values(), lr=args.lr)

        train_data = read_client_data(args.base_data_dir, args.dataset, args.experiment_name, client_id, is_train=True)
        test_data = read_client_data(args.base_data_dir, args.dataset, args.experiment_name, client_id, is_train=False)
        self.train_samples = len(train_data)
        self.train_loader = DataLoader(train_data, args.batch_size, drop_last=True, shuffle=True)
        self.test_loader = DataLoader(test_data, args.batch_size, drop_last=False, shuffle=True)

    def train(self):
        self.model.train()
        for routing, optimizer in ((True, self.opt_route), (False, self.opt)):
            for param in self.private_params:
                param.requires_grad_(routing)
            for param in self.atoms.values():
                param.requires_grad_(not routing)
            for _ in range(self.local_epochs):
                for inputs, labels in self.train_loader:
                    inputs = inputs.to(self.device)
                    labels = labels.to(self.device)
                    optimizer.zero_grad()
                    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                        loss = self.cls_loss(self.model(inputs), labels)
                    loss.backward()
                    optimizer.step()
        torch.cuda.empty_cache()

    @torch.no_grad()
    def test_metrics(self):
        self.model.eval()
        test_num_samples = 0
        test_cls_loss = 0.0
        test_corrects = 0
        for inputs, labels in self.test_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
                logits = self.model(inputs)
                loss = self.cls_loss(logits, labels)
            test_num_samples += labels.shape[0]
            test_cls_loss += loss.item() * labels.shape[0]
            test_corrects += (logits.argmax(dim=1) == labels).sum().item()
        return test_corrects, test_num_samples, test_cls_loss
