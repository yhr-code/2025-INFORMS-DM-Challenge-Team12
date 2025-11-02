# utils/loss.py
import torch

def rmse_global(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.sqrt(((pred - target) ** 2).mean() + eps)

def per_county_rmse_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # pred/target: (B,T,N)
    diff_sq = (pred - target) ** 2
    mse_c = diff_sq.mean(dim=(0,1))          # (N,)
    rmse_c = torch.sqrt(mse_c + eps)         # (N,)
    return rmse_c.mean()

def multi_horizon_split_loss(pred: torch.Tensor, target: torch.Tensor, split: int = 24, eps: float = 1e-8) -> torch.Tensor:
    # 拆成前 split 与后 (T-split)，两个 per-county RMSE 等权
    assert pred.shape == target.shape
    B, T, N = pred.shape
    assert T >= split, f"T={T} < split={split}"
    p1, p2 = pred[:, :split], pred[:, split:]
    t1, t2 = target[:, :split], target[:, split:]
    l1 = per_county_rmse_loss(p1, t1, eps=eps)
    l2 = per_county_rmse_loss(p2, t2, eps=eps)
    return 0.5 * (l1 + l2)
