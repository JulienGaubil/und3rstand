"""Image normalization transforms shared by the datasets and model wrappers."""

import torchvision.transforms as tvf

DUST3R_MEAN = [0.5, 0.5, 0.5]
DUST3R_STD = [0.5, 0.5, 0.5]
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ImageNet normalization, applied to images in [0, 1].
imagenet_norm = tvf.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

# Inverse of the DUSt3R normalization, mapping dataset images back to [0, 1].
dust3r_inv = tvf.Normalize(
    mean=[-m / s for m, s in zip(DUST3R_MEAN, DUST3R_STD)],
    std=[1 / s for s in DUST3R_STD],
)
