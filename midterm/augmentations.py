import torch
from torchvision.transforms import v2


class ContrastiveTransformations:
    """Apply one transform twice and return the two views.

    Each call samples new random parameters, so xi and xj differ.
    The base transform is whatever policy you pass in.
    """

    def __init__(self, base_transforms):
        self.base_transforms = base_transforms

    def __call__(self, x):
        xi = self.base_transforms(x)
        xj = self.base_transforms(x)
        return xi, xj


# mean and std of each color channel, measured on our 90k training images
TINY_MEAN = (0.4803, 0.4482, 0.3976)
TINY_STD = (0.2765, 0.2689, 0.2816)
# the same for CIFAR-100 (the transfer dataset), measured on its 45k training images after the resize to 64x64
CIFAR_MEAN = (0.5079, 0.4860, 0.4410)
CIFAR_STD = (0.2621, 0.2516, 0.2719)


def build_simclr_transform():
    """One SimCLR view of a 64x64 RGB image.

    Same steps as the notebook: crop, horizontal flip, color jitter, grayscale,
    and a gaussian blur. Blur kernels have to be odd, and 10% of 64 is 6, so
    the kernel is 7. Normalization matches build_tiny_imagenet_transforms.
    """
    color_jitter = v2.ColorJitter(0.8, 0.8, 0.8, 0.2)
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomResizedCrop(size=64),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([color_jitter], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=7, sigma=(0.1, 2.0))], p=0.5),
            v2.Normalize(TINY_MEAN, TINY_STD),
        ]
    )


def build_image_transforms(mean, std):
    # mean and std belong to the dataset: TINY_* or CIFAR_*
    train_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.RandomHorizontalFlip(p=0.5),
            v2.Normalize(mean, std),
        ]
    )
    eval_transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std),
        ]
    )
    return train_transform, eval_transform


def build_tiny_imagenet_transforms():
    return build_image_transforms(TINY_MEAN, TINY_STD)


# Corruptions for the robustness test. They get a batch of normalized images [B, 3, 64, 64].
def add_gaussian_noise(x, std):
    # the same kind of noise the denoising autoencoder sees in training
    return x + std * torch.randn_like(x)


def mask_square(x, size):
    # Hide one random size x size square in every image. No model saw this in training.
    # 0 is the mean color, because the images are normalized.
    x = x.clone()
    for image in x:
        top = torch.randint(0, 64 - size + 1, (1,)).item()
        left = torch.randint(0, 64 - size + 1, (1,)).item()
        image[:, top:top + size, left:left + size] = 0
    return x
