# -*- coding: utf-8 -*-
"""VarNet + Soft-SENSE K=2 插件（可插拔性验证）。

与官方 VarNet 的唯一区别：
  * 敏感度图变成 **2 组**（复制官方 sens_net 一套，deepcopy 初始相同，训练分化）
  * VarNetBlock 的 DC/正则从单分量 SENSE 换成 **K=2 双分量 Soft-SENSE**
网络本体（NormUnet、cascade 数、dc_weight）完全不变。
"""

import copy

import torch

import fastmri  # noqa: E402  (vendor shim)

from .varnet import VarNet, _mask_to_folded_batch, _scalar_num_low_frequencies  # noqa: E402


class VarNetK2(VarNet):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.sens_net2 = copy.deepcopy(self.official.sens_net)
        # 打破对称：两组敏感度初始不能完全相同（否则梯度对称、永不分化）
        with torch.no_grad():
            for p2 in self.sens_net2.parameters():
                p2.add_(torch.randn_like(p2) * 0.01)
        for block in self.official.cascades:
            block.forward = self._k2_block_forward(block)

    @staticmethod
    def _k2_block_forward(block):
        def fwd(current_kspace, ref_kspace, mask, sens_maps):
            zero = torch.zeros(1, 1, 1, 1, 1).to(current_kspace)
            soft_dc = torch.where(mask, current_kspace - ref_kspace, zero) * block.dc_weight
            K = sens_maps.shape[1]
            ifft = fastmri.ifft2c(current_kspace)
            comps = []
            for k in range(K):
                img_k = fastmri.complex_mul(
                    ifft, fastmri.complex_conj(sens_maps[:, k])
                ).sum(dim=1, keepdim=True)
                comps.append(block.model(img_k))
            model_img = torch.cat(comps, dim=1)
            model_term_img = fastmri.complex_mul(model_img.unsqueeze(2), sens_maps).sum(dim=1) / K
            model_term = fastmri.fft2c(model_term_img)
            return current_kspace - soft_dc - model_term

        return fwd

    def forward(self, masked_kspace, mask, num_low_frequencies=None, mask_type=("cartesian",),
                use_checkpoint=None, compute_sens_per_coil=False, **kwargs):
        del mask_type, compute_sens_per_coil, kwargs
        adj = self.num_adj_slices
        b, adj_coil, h, w, two = masked_kspace.shape
        coil = adj_coil // adj
        ks = masked_kspace.reshape(b, adj, coil, h, w, two).reshape(b * adj, coil, h, w, two)
        m = _mask_to_folded_batch(mask, b, adj, coil, h, w)
        nlf = _scalar_num_low_frequencies(num_low_frequencies)
        use_ckpt = self.use_checkpoint if use_checkpoint is None else bool(use_checkpoint)

        net = self.official
        if use_ckpt:
            sens1 = torch.utils.checkpoint.checkpoint(net.sens_net, ks, m, nlf, use_reentrant=False)
            sens2 = torch.utils.checkpoint.checkpoint(self.sens_net2, ks, m, nlf, use_reentrant=False)
        else:
            sens1 = net.sens_net(ks, m, nlf)
            sens2 = self.sens_net2(ks, m, nlf)
        sens_maps = torch.stack([sens1, sens2], dim=1)  # (b*adj, 2, coil, h, w, 2)

        kspace_pred = ks.clone()
        for cascade in net.cascades:
            if use_ckpt:
                kspace_pred = torch.utils.checkpoint.checkpoint(
                    cascade, kspace_pred, ks, m, sens_maps, use_reentrant=False)
            else:
                kspace_pred = cascade(kspace_pred, ks, m, sens_maps)

        kp = kspace_pred.reshape(b, adj, coil, h, w, two)[:, self.center_slice]
        kz = ks.reshape(b, adj, coil, h, w, two)[:, self.center_slice]
        img_pred = fastmri.rss(fastmri.complex_abs(fastmri.ifft2c(kp)), dim=1)
        img_zf = fastmri.rss(fastmri.complex_abs(fastmri.ifft2c(kz)), dim=1)

        sens_center = sens_maps[:, 0].reshape(b, adj, coil, h, w, two)[:, self.center_slice]
        sc = sens_center.float() if sens_center.dtype not in (torch.float32, torch.float64, torch.float16) else sens_center
        return {
            "img_pred": img_pred,
            "img_zf": img_zf,
            "sens_maps": torch.view_as_complex(sc.contiguous()),
        }
