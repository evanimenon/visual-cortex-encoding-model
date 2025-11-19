import torch


def voxel_correlation(preds: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    Compute Pearson correlation per voxel.

    preds:   (N, V)
    targets: (N, V)

    returns: (V,) correlations
    """
    preds = preds - preds.mean(dim=0, keepdim=True)
    targets = targets - targets.mean(dim=0, keepdim=True)

    num = (preds * targets).sum(dim=0)
    den = torch.sqrt((preds ** 2).sum(dim=0) * (targets ** 2).sum(dim=0) + 1e-8)
    corr = num / den
    return corr
