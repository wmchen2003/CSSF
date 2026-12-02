import torch
import torch.nn.functional as F


@torch.no_grad()
def reliability_weights(logits, teacher, cfg):
    q, pseudo = teacher.float().max(1)
    s = logits.detach().float().softmax(1).clamp_min(1e-8)
    t = teacher.float().clamp_min(1e-8)
    kl = (s * (s.log() - t.log())).sum(1).clamp_min(0.)
    agreement = torch.exp(-kl / cfg['temperature'])
    floor = torch.where(pseudo > 0, cfg['gamma_fg'], cfg['gamma_bg'])
    return torch.maximum(q * agreement, floor)


def dice_loss(probs, labels, weight=None, foreground_only=False, eps=1e-6):
    target = F.one_hot(labels, probs.shape[1]).permute(0, 3, 1, 2).float()
    if weight is None:
        weight = torch.ones_like(labels, dtype=probs.dtype)
    w = weight[:, None]
    intersection = (w * probs * target).sum((2, 3))
    denom = (w * (probs + target)).sum((2, 3))
    loss = 1. - (2. * intersection + eps) / (denom + eps)
    if foreground_only:
        present = target[:, 1:].sum((2, 3)) > 0
        return ((loss[:, 1:] * present).sum(1) / present.sum(1).clamp_min(1)).mean()
    return loss.mean()


def supervised_loss(logits, labels, beta=1.):
    logits = logits.float()
    return F.cross_entropy(logits, labels) + beta * dice_loss(logits.softmax(1), labels)


def unsupervised_loss(logits, teacher, cfg):
    logits = logits.float()
    pseudo = teacher.argmax(1)
    w = reliability_weights(logits, teacher, cfg)
    ce = (F.cross_entropy(logits, pseudo, reduction='none') * w).mean()
    dice = dice_loss(logits.softmax(1), pseudo, w, foreground_only=True)
    return ce + cfg['beta_u'] * dice
