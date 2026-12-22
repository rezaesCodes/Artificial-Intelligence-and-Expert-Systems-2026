"""Prospective fixes for the NEU-Seg project, not the original training notebook.

Use on validation first. The original notebook, dataset and checkpoints were not
available; do not attribute previously reported results to these functions.
Dependencies: numpy, scipy; torch and pandas for optional notebook helpers.
Run `python project3_correction_helpers.py` for small synthetic metric tests.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
from scipy.ndimage import label


def union_from_confusion(cm):
    """Rows: ground truth; columns: predictions; background is class 0."""
    cm = np.asarray(cm, dtype=np.int64)
    if cm.shape != (4, 4) or np.any(cm < 0):
        raise ValueError('Expected nonnegative 4x4 confusion matrix')
    tp, fp, fn = int(cm[1:, 1:].sum()), int(cm[0, 1:].sum()), int(cm[1:, 0].sum())
    return dict(tp=tp, fp=fp, fn=fn, precision=tp/max(tp+fp, 1),
                recall=tp/max(tp+fn, 1), f1=2*tp/max(2*tp+fp+fn, 1))


def aupro_exact(scores, masks, max_fpr=0.30):
    """Exact threshold sweep with tie grouping and linear endpoint interpolation.

    This is a reference implementation: it can use substantial RAM for millions
    of pixels. Use 8-connected components of the foreground union; every region
    receives equal total weight. Identical scores are processed simultaneously.
    The constant-score convention is linear interpolation between (0,0) and (1,1).
    """
    from sklearn.metrics import roc_curve
    scores = np.asarray(scores, dtype=np.float64)
    gt = np.asarray(masks) > 0
    if scores.shape != gt.shape or gt.ndim != 3 or not np.isfinite(scores).all():
        raise ValueError('Expected matching finite scores and masks of shape N,H,W')
    if not 0 < max_fpr <= 1:
        raise ValueError('max_fpr must lie in (0,1]')
    if not gt.any() or gt.all():
        raise ValueError('Both background and foreground are required')
    weights = np.ones(gt.shape, dtype=np.float64)
    region_count = 0
    for k in range(len(gt)):
        labels, n = label(gt[k], structure=np.ones((3,3), dtype=np.uint8))
        if n:
            counts = np.bincount(labels.ravel())
            positive = labels > 0
            weights[k][positive] = 1.0 / counts[labels[positive]]
            region_count += n
    if not region_count:
        raise ValueError('No connected foreground regions')
    # roc_curve normalizes total positive and negative weights separately.
    # Positive weights sum to the number of regions; each contributes equally.
    fpr, pro, _ = roc_curve(gt.ravel(), scores.ravel(), sample_weight=weights.ravel(),
                            drop_intermediate=False)
    # Preserve the threshold order for vertical segments at repeated FPR values.
    j = np.searchsorted(fpr, max_fpr, side='right')
    x, y = fpr[:j].copy(), pro[:j].copy()
    if x[-1] < max_fpr:
        interp = y[-1] + (pro[j]-y[-1]) * (max_fpr-x[-1]) / (fpr[j]-x[-1])
        x = np.append(x, max_fpr)
        y = np.append(y, interp)
    area = np.trapezoid(y, x) if hasattr(np, 'trapezoid') else np.trapz(y, x)
    return float(area / max_fpr), x, y


@contextmanager
def preserved_eval(model):
    """Preserve every module's mode, including frozen BatchNorm submodules."""
    import torch
    modes = [(m, m.training) for m in model.modules()]
    try:
        model.eval()
        with torch.inference_mode():
            yield
    finally:
        for module, training in modes:
            module.training = training


def inspect_output(model, device, hw=(192, 192)):
    import torch
    with preserved_eval(model):
        logits = model(torch.zeros((1, 1, *hw), device=device))
        assert tuple(logits.shape) == (1, 4, *hw), logits.shape
        return tuple(logits.shape)


def state_hash(model):
    """Includes parameters AND buffers; compare BEFORE training."""
    digest = hashlib.sha256()
    for key, tensor in sorted(model.state_dict().items()):
        digest.update(key.encode())
        data = tensor.detach().cpu().contiguous().numpy()
        digest.update(str(data.dtype).encode())
        digest.update(str(data.shape).encode())
        digest.update(data.tobytes())
    return digest.hexdigest()


def batch1_latency(model, device, hw=(192, 192), warmup=20, runs=100):
    """Synchronized forward-only single-image latency, ms; excludes transfers."""
    import torch
    device = torch.device(device)
    if warmup < 0 or runs < 1:
        raise ValueError('Invalid warmup/runs')
    x = torch.zeros((1, 1, *hw), device=device)
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    with preserved_eval(model):
        for _ in range(warmup):
            model(x)
        sync()
        samples = []
        for _ in range(runs):
            sync(); start = time.perf_counter()
            model(x); sync()
            samples.append(1000 * (time.perf_counter() - start))
    return {'median_ms': float(np.median(samples)), 'p95_ms': float(np.percentile(samples, 95)),
            'runs': runs, 'warmup': warmup, 'batch': 1}


def component_recall(predictions, masks, min_coverage=0.5, max_area=None, class_id=None):
    """Region-level detection: fraction of GT components with required coverage.

    Not instance matching: a single predicted region may cover multiple GT regions.
    If class_id is None, evaluate the union of foreground classes.
    """
    p, g = np.asarray(predictions), np.asarray(masks)
    if p.shape != g.shape or p.ndim != 3 or not 0 < min_coverage <= 1:
        raise ValueError('Invalid shape or coverage')
    p = p > 0 if class_id is None else p == class_id
    g = g > 0 if class_id is None else g == class_id
    hits = count = covered = pixels = 0
    for pi, gi in zip(p, g):
        labels, n = label(gi, structure=np.ones((3,3), dtype=np.uint8))
        sizes = np.bincount(labels.ravel(), minlength=n+1)
        overlaps = np.bincount(labels[pi].ravel(), minlength=n+1)
        for k in range(1, n+1):
            if max_area is None or sizes[k] <= max_area:
                count += 1
                hits += int(overlaps[k] / sizes[k] >= min_coverage)
                covered += int(overlaps[k]); pixels += int(sizes[k])
    return {'components': count, 'detected': hits,
            'component_recall': hits/count if count else None,
            'pixel_recall': covered/pixels if pixels else None}


def relative_translation_limit(hw, base_px=8, reference=192):
    """Return max horizontal and vertical translations at the target resolution."""
    h, w = hw
    return round(base_px*w/reference), round(base_px*h/reference)


def export_notebook_results(directory='results', **tables):
    """Pass actual DataFrames by name, e.g. test_metrics=main_test_df."""
    import torch
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        if not name.isidentifier():
            raise ValueError('Use simple table names')
        table.to_csv(directory/f'{name}.csv', index=False)
    metadata = {'python': platform.python_version(), 'numpy': np.__version__,
                'torch': torch.__version__, 'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    (directory/'environment.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')


if __name__ == '__main__':
    # Synthetic checks, not project performance tests.
    gt = np.array([[[0, 0, 0], [0, 1, 0], [0, 0, 0]]], dtype=np.uint8)
    assert np.isclose(aupro_exact(gt.astype(float), gt)[0], 1.0)
    assert np.isclose(aupro_exact(np.ones_like(gt, float), gt)[0], 0.15)
    assert np.isclose(aupro_exact(1.0-gt, gt)[0], 0.0)
    assert component_recall(gt, gt)['component_recall'] == 1.0
    assert component_recall(np.zeros_like(gt), gt)['component_recall'] == 0.0
    assert union_from_confusion(np.eye(4, dtype=int))['f1'] == 1.0
    assert relative_translation_limit((96,96)) == (4,4)
    print('Synthetic metric and translation tests passed.')
