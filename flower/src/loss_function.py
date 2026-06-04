import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


EPS = 1e-15

class DWFL(nn.Module):

    def __init__(self, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma
    
    def forward(self, logits: Tensor, targets: Tensor, weights: Tensor) -> Tensor:        
        weights = weights.to(logits.device).unsqueeze(0)


        log_p = F.log_softmax(logits, dim=-1)
        p = log_p.exp()

        if targets.dim() == 1:
            t = F.one_hot(targets, num_classes=logits.shape[-1]).float()
        else: 
            t = targets.float()


        p_t = (p * t).sum(dim=-1, keepdim=True) 
        focal_weight = (1.0 - p_t) ** self.gamma
        ce_loss = -t * log_p
        weighted_loss = weights * focal_weight * ce_loss

        return weighted_loss.sum(dim=-1).mean()


def f1_per_class(y_pred: Tensor, y_true: Tensor, num_classes: int) -> Tensor:
    
    y_pred = torch.argmax(y_pred, dim=1)

    f1_scores = []

    for _class in range(num_classes):
        tp = ((y_pred == _class) & (y_true == _class)).sum().float()
        fp = ((y_pred == _class) & (y_true != _class)).sum().float()
        fn = ((y_pred != _class) & (y_true == _class)).sum().float()

        precision = tp / (tp + fp + EPS)
        recall = tp / (tp + fn + EPS)

        f1 = 2 * precision * recall / (precision + recall + EPS)
        f1_scores.append(f1)

    return torch.stack(f1_scores)
        

def update_weights_from_f1(all_client_f1: list[Tensor], current_weights: Tensor, alpha: float = 0.8) -> Tensor:
    if not all_client_f1:
        return current_weights
        
    mean_f1 = torch.stack(all_client_f1).mean(dim=0)
    
    numerator = 1.0 - mean_f1
    denominator = numerator.max() + EPS 
    new_weights = numerator / denominator 

    updated_weights = alpha * new_weights + (1.0 - alpha) * current_weights
    return updated_weights