import torch
import numpy as np
import math
import random
import os

def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def rmse(pred, target):
    return torch.sqrt(torch.mean((pred - target)**2))

def inverse_outage_transform(y_pred, log1p_outage: bool):
    if log1p_outage:
        return torch.expm1(y_pred)
    return y_pred



def build_warmup_cosine_scheduler(optimizer, base_lr, min_lr, warmup_epochs, total_epochs):
    """
    epoch 级别 Warmup + Cosine (余弦到 min_lr).
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = (epoch - warmup_epochs) / float(max(1, total_epochs - warmup_epochs))
        cosine = 0.5 * (1 + math.cos(math.pi * progress))
        return (min_lr / base_lr) + (1 - min_lr / base_lr) * cosine
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)



