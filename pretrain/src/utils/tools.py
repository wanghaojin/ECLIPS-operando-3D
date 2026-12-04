import torch.nn.functional as F

def cosine_normal_loss(pred, target, eps=1e-8):
    """
    pred/target: [B,3,H,W]
    return scalar loss = mean(1 - cos)
    """
    pred_n = F.normalize(pred, p=2, dim=1, eps=eps)
    target_n = F.normalize(target, p=2, dim=1, eps=eps)
    cos = (pred_n * target_n).sum(dim=1)   # [B,H,W]
    return (1.0 - cos).mean()
