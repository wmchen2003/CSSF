import math
import torch
import torch.nn.functional as F


def age_threshold(epoch, warmup, rampup, maximum):
    u = min(max((epoch - warmup) / max(rampup, 1), 0.), 1.)
    return maximum * math.exp(-5. * (1. - u) ** 2)


@torch.no_grad()
def foreground_discrepancy(student, teacher):
    s = student.argmax(1).ne(0).flatten(1)
    t = teacher.argmax(1).ne(0).flatten(1)
    den = s.sum(1) + t.sum(1)
    overlap = 2. * (s & t).sum(1) / den.clamp_min(1)
    return torch.where(den > 0, 1. - overlap, torch.zeros_like(overlap))


@torch.no_grad()
def patch_scores(probs, patch_size, min_foreground=0.):
    q, y = probs.max(1)
    fg = y.ne(0).float().unsqueeze(1)
    rho = F.avg_pool2d(fg, patch_size, patch_size).flatten(1)
    mass = F.avg_pool2d(q.unsqueeze(1) * fg, patch_size, patch_size).flatten(1)
    scores = mass / rho.clamp_min(1e-12)
    return scores, (rho > 0) & (rho >= min_foreground)


def source_indices(n, device):
    if n < 2:
        return torch.arange(n, device=device)
    order = torch.randperm(n, device=device)
    source = torch.empty_like(order)
    source[order] = order.roll(1)
    return source


@torch.no_grad()
def mix_regions(images, teacher, discrepancy, epoch, cfg):
    """Mix weak images and teacher distributions using identical patch coordinates."""
    n, _, h, w = images.shape
    x, p = images.clone(), teacher.clone()
    stats = {'easy': 0, 'hard': 0, 'mixed': 0, 'total': n}
    if n < 2:
        return x, p, stats
    source = source_indices(n, images.device).tolist()
    k = cfg['patch_size']
    if h % k or w % k:
        raise ValueError('Image dimensions must be divisible by patch_size')
    scores, eligible = patch_scores(teacher, k, cfg['min_foreground'])
    age = age_threshold(epoch, cfg['warmup'], cfg['rampup'], cfg['age_max'])
    cols = w // k
    for i, j in enumerate(source):
        hard = epoch >= cfg['warmup'] and discrepancy[i].item() < age
        target_q, source_q = scores[i][:, None], scores[j][None, :]
        valid = eligible[i][:, None] & eligible[j][None, :]
        valid &= source_q <= target_q if hard else source_q >= target_q
        pairs = valid.nonzero(as_tuple=False)
        if len(pairs) == 0:
            continue
        a, b = pairs[torch.randint(len(pairs), (1,), device=pairs.device)[0]].tolist()
        ar, ac = divmod(a, cols)
        br, bc = divmod(b, cols)
        tr, tc = slice(ar*k, (ar+1)*k), slice(ac*k, (ac+1)*k)
        sr, sc = slice(br*k, (br+1)*k), slice(bc*k, (bc+1)*k)
        x[i, :, tr, tc] = images[j, :, sr, sc]
        p[i, :, tr, tc] = teacher[j, :, sr, sc]
        stats['mixed'] += 1
        stats['hard' if hard else 'easy'] += 1
    return x, p, stats
