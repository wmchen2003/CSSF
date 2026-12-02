import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def binary_metrics(pred, truth):
    pred, truth = np.asarray(pred, bool), np.asarray(truth, bool)
    a, b = pred.sum(), truth.sum()
    if not (a or b):
        return None
    intersection = (pred & truth).sum()
    dice = 2.*intersection/(a+b)
    iou = intersection/(a+b-intersection)
    if not a or not b:
        # Explicit finite penalty for one-empty masks, in pixels.
        hd95 = assd = float(np.hypot(*[s-1 for s in pred.shape]))
    else:
        ps = pred ^ binary_erosion(pred)
        ts = truth ^ binary_erosion(truth)
        d1 = distance_transform_edt(~ts)[ps]
        d2 = distance_transform_edt(~ps)[ts]
        hd95 = np.percentile(np.concatenate([d1,d2]),95)
        assd = (d1.sum()+d2.sum())/(len(d1)+len(d2))
    return np.array([dice, iou, hd95, assd], dtype=float)


def image_metrics(pred, truth):
    # Macro average over foreground classes present in the prediction or reference.
    values = [binary_metrics(pred == c, truth == c) for c in (1,2,3)]
    valid = [v for v in values if v is not None]
    return np.mean(valid,axis=0) if valid else np.array([1.,1.,0.,0.])


def summarize(records, bootstrap=1000, seed=11):
    # Sample patients, not individual correlated images, for confidence intervals.
    groups = {}
    for patient, values in records:
        groups.setdefault(patient, []).append(values)
    if not groups:
        raise ValueError('No evaluation samples')
    scores = np.stack([np.mean(v,axis=0) for v in groups.values()])
    means = scores.mean(0)
    result = {}
    rng = np.random.default_rng(seed)
    intervals = None
    if bootstrap:
        samples = np.stack([scores[rng.integers(len(scores),size=len(scores))].mean(0) for _ in range(bootstrap)])
        intervals = np.percentile(samples, [2.5,97.5],axis=0)
    for i, name in enumerate(('dice','iou','hd95','assd')):
        result[name] = float(means[i])
        if intervals is not None:
            result[name+'_ci95'] = intervals[:,i].tolist()
    return result
