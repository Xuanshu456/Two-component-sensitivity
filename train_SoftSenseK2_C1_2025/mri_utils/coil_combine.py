"""
Copyright (c) Facebook, Inc. and its affiliates.

This source code is licensed under the MIT license found in the
LICENSE file in the root directory of this source tree.
"""

import torch

from .math import complex_abs_sq, complex_conj, complex_mul
from .fftc import fft2c_new as fft2c
from .fftc import ifft2c_new as ifft2c


def rss(data: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """
    Compute the Root Sum of Squares (RSS).

    RSS is computed assuming that dim is the coil dimension.

    Args:
        data: The input tensor
        dim: The dimensions along which to apply the RSS transform

    Returns:
        The RSS value.
    """
    return torch.sqrt((data**2).sum(dim))


def rss_complex(data: torch.Tensor, dim: int = 0) -> torch.Tensor:
    """
    Compute the Root Sum of Squares (RSS) for complex inputs.

    RSS is computed assuming that dim is the coil dimension.

    Args:
        data: The input tensor
        dim: The dimensions along which to apply the RSS transform

    Returns:
        The RSS value.
    """
    return torch.sqrt(complex_abs_sq(data).sum(dim))

def sens_expand(x: torch.Tensor, sens_maps: torch.Tensor, num_adj_slices: int = 1) -> torch.Tensor:
    """
    Coil Expand with sensitivity maps.
    """
    _, c, _, _, _ = sens_maps.shape
    return fft2c(complex_mul(x.repeat_interleave(c // num_adj_slices, dim=1), sens_maps))

def sens_reduce(x: torch.Tensor, sens_maps: torch.Tensor, num_adj_slices: int = 1) -> torch.Tensor:
    """
    Coil Combine with sensitivity maps.
    """
    b, c, h, w, _ = x.shape
    x = ifft2c(x)
    x = complex_mul(x, complex_conj(sens_maps))
    return x.view(b, num_adj_slices, c // num_adj_slices, h, w, 2).sum(dim=2, keepdim=False)


def soft_sense_expand(img_components: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
    """
    Soft-SENSE expand with explicit component and coil dimensions.

    Args:
        img_components: Image components with shape ``(b, K, adj, h, w, 2)``.
        sens_maps: Sensitivity maps with shape ``(b, K, adj, coil, h, w, 2)``.

    Returns:
        Multi-coil k-space with shape ``(b, adj * coil, h, w, 2)``.
    """
    if img_components.ndim != 6 or sens_maps.ndim != 7:
        raise ValueError("Soft-SENSE expects img_components (b, K, adj, h, w, 2) and sens_maps (b, K, adj, coil, h, w, 2).")
    if img_components.shape[-1] != 2 or sens_maps.shape[-1] != 2:
        raise ValueError("Last dimension must be 2 for complex tensors.")
    b, num_maps, num_adj_slices, h, w, _ = img_components.shape
    sb, sk, sadj, coil, sh, sw, _ = sens_maps.shape
    if (b, num_maps, num_adj_slices, h, w) != (sb, sk, sadj, sh, sw):
        raise ValueError("Image components and sensitivity maps have incompatible shapes.")

    coil_images = complex_mul(img_components.unsqueeze(3), sens_maps).sum(dim=1)
    coil_images = coil_images.reshape(b, num_adj_slices * coil, h, w, 2)
    return fft2c(coil_images)


def soft_sense_reduce(kspace: torch.Tensor, sens_maps: torch.Tensor) -> torch.Tensor:
    """
    Soft-SENSE reduce with explicit component and coil dimensions.

    Args:
        kspace: Multi-coil k-space with shape ``(b, adj * coil, h, w, 2)``.
        sens_maps: Sensitivity maps with shape ``(b, K, adj, coil, h, w, 2)``.

    Returns:
        Image components with shape ``(b, K, adj, h, w, 2)``.
    """
    if kspace.ndim != 5 or sens_maps.ndim != 7:
        raise ValueError("Soft-SENSE expects kspace (b, adj * coil, h, w, 2) and sens_maps (b, K, adj, coil, h, w, 2).")
    if kspace.shape[-1] != 2 or sens_maps.shape[-1] != 2:
        raise ValueError("Last dimension must be 2 for complex tensors.")
    b, adj_coil, h, w, _ = kspace.shape
    sb, _, num_adj_slices, coil, sh, sw, _ = sens_maps.shape
    if (b, adj_coil, h, w) != (sb, num_adj_slices * coil, sh, sw):
        raise ValueError("K-space and sensitivity maps have incompatible shapes.")

    coil_images = ifft2c(kspace).reshape(b, num_adj_slices, coil, h, w, 2)
    coil_images = coil_images.unsqueeze(1)
    return complex_mul(coil_images, complex_conj(sens_maps)).sum(dim=3)
