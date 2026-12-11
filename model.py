import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


BACKBONES = {
    "Cifar10": "vit_small_patch16_224",
    "Cifar100": "vit_base_patch16_224",
    "TinyImageNet": "vit_small_patch16_224",
    "PACS": "vit_base_patch16_224",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
DATASET_CONFIGS = {
    "Cifar10": (10, 0.5, 0.5),
    "Cifar100": (100, 0.5, 0.5),
    "TinyImageNet": (200, 0.5, 0.5),
    "PACS": (7, 0.0, 1.0),
}
_PRETRAINED_STATE = {}


class LoRALinear(nn.Module):
    def __init__(self, base, rank=8, alpha=16):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.coeff = nn.Parameter(torch.ones(rank))
        self.register_buffer("block_index", torch.arange(rank))

    def forward(self, inputs):
        output = self.base(inputs)
        gate = self.coeff[self.block_index]
        hidden = F.linear(inputs.to(self.lora_A.dtype), self.lora_A) * gate
        return output + F.linear(hidden, self.lora_B).to(output.dtype) * self.scaling


class FedDiCoModel(nn.Module):
    def __init__(self, dataset, backbone=None):
        super().__init__()
        if backbone is None:
            backbone = BACKBONES[dataset]
        self.backbone = timm.create_model(backbone, pretrained=backbone not in _PRETRAINED_STATE, num_classes=0)
        if backbone not in _PRETRAINED_STATE:
            _PRETRAINED_STATE[backbone] = self.backbone.state_dict()
        else:
            self.backbone.load_state_dict(_PRETRAINED_STATE[backbone])
        self.backbone.requires_grad_(False)
        for block in self.backbone.blocks:
            block.attn.qkv = LoRALinear(block.attn.qkv)

        num_classes, data_mean, data_std = DATASET_CONFIGS[dataset]
        self.head = nn.Linear(self.backbone.num_features, num_classes)
        self.img_size = self.backbone.patch_embed.img_size[0]
        mean = torch.tensor(IMAGENET_MEAN)
        std = torch.tensor(IMAGENET_STD)
        self.register_buffer("renorm_scale", (data_std / std).view(1, 3, 1, 1))
        self.register_buffer("renorm_shift", ((data_mean - mean) / std).view(1, 3, 1, 1))

    def forward(self, inputs):
        inputs = inputs * self.renorm_scale + self.renorm_shift
        if inputs.size(-1) != self.img_size:
            inputs = F.interpolate(inputs, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return self.head(self.backbone(inputs))
