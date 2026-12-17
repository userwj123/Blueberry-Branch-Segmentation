"""Binary, ignore-aware adaptations of soft-clDice and Skeleton Recall."""
import numpy as np
import torch
from scipy.ndimage import binary_dilation
from skimage.morphology import skeletonize
from torch.nn import functional as F


def soft_erode(image):
    vertical = -F.max_pool2d(-image, (3, 1), stride=1, padding=(1, 0))
    horizontal = -F.max_pool2d(-image, (1, 3), stride=1, padding=(0, 1))
    return torch.minimum(vertical, horizontal)


def soft_skeleton(image, iterations):
    # Soft morphological thinning from Shit et al. (CVPR 2021).
    opened = F.max_pool2d(soft_erode(image), 3, stride=1, padding=1)
    skeleton = (image - opened).relu()
    for _ in range(iterations):
        image = soft_erode(image)
        opened = F.max_pool2d(soft_erode(image), 3, stride=1, padding=1)
        delta = (image - opened).relu()
        skeleton = skeleton + (delta - skeleton * delta).relu()
    return skeleton


def topology_loss(probability, target, method, iterations=10):
    valid = target != 255
    truth = target == 1
    probability = probability * valid
    axes = (1, 2)
    positive = truth.any(dim=axes)
    if not positive.any():
        return probability.sum() * 0
    if method == 'skeleton_recall':
        # Kirchhoff et al. (ECCV 2024): tube around the ground-truth skeleton,
        # restricted to the actual annotated foreground.
        tubes = np.stack([
            binary_dilation(skeletonize(mask), iterations=2) & mask
            for mask in truth.detach().cpu().numpy()
        ])
        tubes = torch.from_numpy(tubes).to(probability.device)
        recall = (probability * tubes).sum(dim=axes) / tubes.sum(dim=axes).clamp_min(1)
        return (1 - recall[positive]).mean()
    if method != 'cldice':
        raise ValueError(f'Unknown topology loss: {method}')
    truth = truth.to(probability.dtype)
    predicted = soft_skeleton(probability[:, None], iterations)[:, 0] * valid
    reference = soft_skeleton(truth[:, None], iterations)[:, 0]
    eps = 1e-6
    precision = ((predicted * truth).sum(dim=axes) + eps) / (predicted.sum(dim=axes) + eps)
    recall = ((reference * probability).sum(dim=axes) + eps) / (reference.sum(dim=axes) + eps)
    return (1 - (2 * precision * recall) / (precision + recall).clamp_min(eps))[positive].mean()
