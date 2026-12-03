"""
This file contains one implementation of the PromptMR+ model. default is v2.
"""
import math
from typing import List, Optional, Tuple, Union
import torch
from torch import nn
import torch.nn.functional as F
from einops import rearrange
from mri_utils import (
    fft2c,
    ifft2c,
    complex_mul,
    rss,
    complex_abs,
    complex_abs_sq,
    complex_conj,
    rss_complex,
    soft_sense_expand,
    soft_sense_reduce,
)
from .utils import KspaceACSExtractor, conv, CAB, DownBlock, UpBlock, SkipBlock, PromptBlock


class PromptUnet(nn.Module):
    def __init__(self,
                in_chans: int,
                out_chans: int,
                n_feat0: int,
                feature_dim: List[int],
                prompt_dim: List[int],
                len_prompt: List[int],
                prompt_size: List[int],
                n_enc_cab: List[int],
                n_dec_cab: List[int],
                n_skip_cab: List[int],
                n_bottleneck_cab: int,
                kernel_size=3,
                reduction=4,
                act=nn.PReLU(),
                bias=False,
                no_use_ca=False,
                learnable_prompt=False,
                adaptive_input=False,
                n_buffer=0,
                n_history=0,
                 ):
        super().__init__()
        self.feature_dim = feature_dim
        self.n_history = n_history
        self.n_buffer = n_buffer if adaptive_input else 0

        in_chans = in_chans * (1+self.n_buffer) if adaptive_input else in_chans
        out_chans = out_chans * (1+self.n_buffer) if adaptive_input else out_chans

        # Feature extraction
        self.feat_extract = conv(in_chans, n_feat0, kernel_size, bias=bias)

        # Encoder - 3 DownBlocks
        self.enc_level1 = DownBlock(n_feat0, feature_dim[0], n_enc_cab[0], kernel_size, reduction, bias, act, no_use_ca, first_act=True)
        self.enc_level2 = DownBlock(feature_dim[0], feature_dim[1], n_enc_cab[1], kernel_size, reduction, bias, act, no_use_ca)
        self.enc_level3 = DownBlock(feature_dim[1], feature_dim[2], n_enc_cab[2], kernel_size, reduction, bias, act, no_use_ca)

        # Skip Connections - 3 SkipBlocks
        self.skip_attn1 = SkipBlock(n_feat0, n_skip_cab[0], kernel_size, reduction, bias, act, no_use_ca)
        self.skip_attn2 = SkipBlock(feature_dim[0], n_skip_cab[1], kernel_size, reduction, bias, act, no_use_ca)
        self.skip_attn3 = SkipBlock(feature_dim[1], n_skip_cab[2], kernel_size, reduction, bias, act, no_use_ca)

        # Bottleneck
        self.bottleneck = nn.Sequential(*[CAB(feature_dim[2], kernel_size, reduction, bias, act, no_use_ca)
                                          for _ in range(n_bottleneck_cab)])
        # Decoder - 3 UpBlocks
        self.prompt_level3 = PromptBlock(prompt_dim[2], len_prompt[2], prompt_size[2], feature_dim[2], learnable_prompt)
        self.dec_level3 = UpBlock(feature_dim[2], feature_dim[1], prompt_dim[2], n_dec_cab[2], kernel_size, reduction, bias, act, no_use_ca, n_history)

        self.prompt_level2 = PromptBlock(prompt_dim[1], len_prompt[1], prompt_size[1], feature_dim[1], learnable_prompt)
        self.dec_level2 = UpBlock(feature_dim[1], feature_dim[0], prompt_dim[1], n_dec_cab[1], kernel_size, reduction, bias, act, no_use_ca, n_history)

        self.prompt_level1 = PromptBlock(prompt_dim[0], len_prompt[0], prompt_size[0], feature_dim[0], learnable_prompt)
        self.dec_level1 = UpBlock(feature_dim[0], n_feat0, prompt_dim[0], n_dec_cab[0], kernel_size, reduction, bias, act, no_use_ca, n_history)

        # OutConv
        self.conv_last = conv(n_feat0, out_chans, 5, bias=bias)

    def forward(self, x, history_feat: Optional[List[torch.Tensor]] = None):
        if history_feat is None:
            history_feat = [None, None, None]

        history_feat3, history_feat2, history_feat1 = history_feat
        current_feat = []

        # 0. featue extraction
        x = self.feat_extract(x)

        # 1. encoder
        x, enc1 = self.enc_level1(x)
        x, enc2 = self.enc_level2(x)
        x, enc3 = self.enc_level3(x)

        # 2. bottleneck
        x = self.bottleneck(x)

        # 3. decoder
        current_feat.append(x.clone())
        dec_prompt3 = self.prompt_level3(x)
        x = self.dec_level3(x, dec_prompt3, self.skip_attn3(enc3), history_feat3)

        current_feat.append(x.clone())
        dec_prompt2 = self.prompt_level2(x)
        x = self.dec_level2(x, dec_prompt2, self.skip_attn2(enc2), history_feat2)

        current_feat.append(x.clone())
        dec_prompt1 = self.prompt_level1(x)
        x = self.dec_level1(x, dec_prompt1, self.skip_attn1(enc1), history_feat1)

        # 4. last conv
        if self.n_history > 0:
            for i, history_feat_i in enumerate(history_feat):
                if history_feat_i is None:  # for the first cascade, repeat the current feature
                    history_feat[i] = torch.cat([torch.tile(current_feat[i], (1, self.n_history, 1, 1))], dim=1)
                else:  # for the rest cascades: pop the oldest feature and append the current feature
                    history_feat[i] = torch.cat([current_feat[i], history_feat[i][:, :-self.feature_dim[2-i]]], dim=1)
        return self.conv_last(x), history_feat


class NormPromptUnet(nn.Module):
    def __init__(
        self,
        in_chans: int,
        out_chans: int,
        n_feat0: int,
        feature_dim: List[int],
        prompt_dim: List[int],
        len_prompt: List[int],
        prompt_size: List[int],
        n_enc_cab: List[int],
        n_dec_cab: List[int],
        n_skip_cab: List[int],
        n_bottleneck_cab: int,
        no_use_ca: bool = False,
        learnable_prompt=False,
        adaptive_input=False,
        n_buffer=0,
        n_history=0,
    ):

        super().__init__()
        self.n_history = n_history
        self.n_buffer = n_buffer
        self.unet = PromptUnet(in_chans=in_chans,
                               out_chans=out_chans,
                               n_feat0=n_feat0,
                               feature_dim=feature_dim,
                               prompt_dim=prompt_dim,
                               len_prompt=len_prompt,
                               prompt_size=prompt_size,
                               n_enc_cab=n_enc_cab,
                               n_dec_cab=n_dec_cab,
                               n_skip_cab=n_skip_cab,
                               n_bottleneck_cab=n_bottleneck_cab,
                               no_use_ca=no_use_ca,
                               learnable_prompt=learnable_prompt,
                               adaptive_input=adaptive_input,
                               n_buffer=n_buffer,
                               n_history=n_history,
                               )

    def complex_to_chan_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w, two = x.shape
        assert two == 2
        return rearrange(x, 'b c h w two -> b (two c) h w')

    def chan_complex_to_last_dim(self, x: torch.Tensor) -> torch.Tensor:
        b, c2, h, w = x.shape
        assert c2 % 2 == 0
        return rearrange(x, 'b (two c) h w -> b c h w two', two=2).contiguous()

    def norm(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, c, h, w = x.shape
        x = x.reshape(b, c * h * w)

        mean = x.mean(dim=1).view(b, 1, 1, 1)
        std = x.std(dim=1).view(b, 1, 1, 1).clamp_min(1e-8)

        x = x.view(b, c, h, w)
        return (x - mean) / std, mean, std

    def unnorm(self, x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> torch.Tensor:
        return x * std + mean

    def pad(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[List[int], List[int], int, int]]:
        _, _, h, w = x.shape
        w_mult = ((w - 1) | 7) + 1
        h_mult = ((h - 1) | 7) + 1
        w_pad = [math.floor((w_mult - w) / 2), math.ceil((w_mult - w) / 2)]
        h_pad = [math.floor((h_mult - h) / 2), math.ceil((h_mult - h) / 2)]
        # TODO: fix this type when PyTorch fixes theirs
        # the documentation lies - this actually takes a list
        # https://github.com/pytorch/pytorch/blob/master/torch/nn/functional.py#L3457
        # https://github.com/pytorch/pytorch/pull/16949
        x = F.pad(x, w_pad + h_pad)

        return x, (h_pad, w_pad, h_mult, w_mult)

    def unpad(self, x: torch.Tensor,
              h_pad: List[int], w_pad: List[int], h_mult: int, w_mult: int) -> torch.Tensor:
        return x[..., h_pad[0]: h_mult - h_pad[1], w_pad[0]: w_mult - w_pad[1]]

    def forward(self, x: torch.Tensor,
                history_feat: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
                buffer: torch.Tensor = None):
        if not x.shape[-1] == 2:
            raise ValueError("Last dimension must be 2 for complex.")
        cc = x.shape[1]
        if buffer is not None:
            x = torch.cat([x, buffer], dim=1)

        # get shapes for unet and normalize
        x = self.complex_to_chan_dim(x)
        x, mean, std = self.norm(x)
        x, pad_sizes = self.pad(x)

        x, history_feat = self.unet(x, history_feat)

        # get shapes back and unnormalize
        x = self.unpad(x, *pad_sizes)
        x = self.unnorm(x, mean, std)
        x = self.chan_complex_to_last_dim(x)

        if buffer is not None:
            x, _, latent, _ = torch.split(x, [cc, cc, cc, x.shape[1] - 3*cc], dim=1)
        else:
            latent = None
        return x, latent, history_feat


class PromptMRBlock(nn.Module):

    def __init__(self, model: nn.Module, num_adj_slices=5, num_sense_maps=1):

        super().__init__()
        self.num_adj_slices = num_adj_slices
        self.num_sense_maps = num_sense_maps
        self.model = model
        self.dc_weight = nn.Parameter(torch.ones(1))

    def components_to_explicit(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(
            x,
            "b (k adj) h w two -> b k adj h w two",
            k=self.num_sense_maps,
            adj=self.num_adj_slices,
        ).contiguous()

    def explicit_to_components(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(x, "b k adj h w two -> b (k adj) h w two").contiguous()

    def forward(
        self,
        current_img: torch.Tensor,
        img_zf: torch.Tensor,
        latent: torch.Tensor,
        mask: torch.Tensor,
        sens_maps: torch.Tensor,
        history_feat: Optional[Tuple[torch.Tensor, ...]] = None
    ):
        zero = torch.zeros(1, 1, 1, 1, 1).to(current_img)
        current_kspace = soft_sense_expand(self.components_to_explicit(current_img), sens_maps)
        ffx = self.explicit_to_components(
            soft_sense_reduce(torch.where(mask, current_kspace, zero), sens_maps)
        )
        if self.model.n_buffer > 0:
            # adaptive input. buffer: A^H*A*x_i, s_i, x0, A^H*A*x_i-x0
            buffer = torch.cat([ffx] + [latent]*(self.model.n_buffer-3) + [img_zf, ffx-img_zf], dim=1)
        else:
            buffer = None
            
        soft_dc = (ffx - img_zf) * self.dc_weight
        model_term, latent, history_feat = self.model(current_img, history_feat, buffer)
        img_pred = current_img - soft_dc - model_term
        return img_pred, latent, history_feat


class PromptMR(nn.Module):

    def __init__(
        self,
        num_cascades: int,
        num_adj_slices: int,
        n_feat0: int,
        feature_dim: List[int],
        prompt_dim: List[int],
        sens_n_feat0: int,
        sens_feature_dim: List[int],
        sens_prompt_dim: List[int],
        len_prompt: List[int],
        prompt_size: List[int],
        n_enc_cab: List[int],
        n_dec_cab: List[int],
        n_skip_cab: List[int],
        n_bottleneck_cab: int,
        no_use_ca: bool = False,
        sens_len_prompt: Optional[List[int]] = None,
        sens_prompt_size: Optional[List[int]] = None,
        sens_n_enc_cab: Optional[List[int]] = None,
        sens_n_dec_cab: Optional[List[int]] = None,
        sens_n_skip_cab: Optional[List[int]] = None,
        sens_n_bottleneck_cab: Optional[List[int]] = None,
        sens_no_use_ca: Optional[bool] = None,
        mask_center: bool = True,
        learnable_prompt: bool = False,
        adaptive_input: bool = False,
        n_buffer: int = 4,
        n_history: int = 0,
        use_sens_adj: bool = True,
        use_coil_context: bool = True,
        num_sense_maps: int = 1,
        dual_sense_sme: bool = False,
    ):

        super().__init__()
        self.num_cascades = num_cascades
        self.num_adj_slices = num_adj_slices
        self.num_sense_maps = num_sense_maps
        self.center_slice = num_adj_slices//2
        self.n_history = n_history
        self.n_buffer = n_buffer
        # dual_sense_sme=False keeps the original C1 design: one shared SME
        # trunk that emits `num_sense_maps` maps. True is the "NV-style graft"
        # ablation arm (two independent SME networks, one per map) and must be
        # requested explicitly, otherwise every K2 run silently gains ~1.9M
        # parameters and stops being comparable with the 93.8M baseline.
        self.dual_sense_sme = bool(dual_sense_sme and num_sense_maps >= 2)
        self.sens_net = SensitivityModel(
            num_adj_slices=num_adj_slices,
            num_sense_maps=(1 if self.dual_sense_sme else num_sense_maps),
            n_feat0=sens_n_feat0,
            feature_dim=sens_feature_dim,
            prompt_dim=sens_prompt_dim,
            len_prompt=sens_len_prompt if sens_len_prompt is not None else len_prompt,
            prompt_size=sens_prompt_size if sens_prompt_size is not None else prompt_size,
            n_enc_cab=sens_n_enc_cab if sens_n_enc_cab is not None else n_enc_cab,
            n_dec_cab=sens_n_dec_cab if sens_n_dec_cab is not None else n_dec_cab,
            n_skip_cab=sens_n_skip_cab if sens_n_skip_cab is not None else n_skip_cab,
            n_bottleneck_cab=sens_n_bottleneck_cab if sens_n_bottleneck_cab is not None else n_bottleneck_cab,
            no_use_ca=sens_no_use_ca if sens_no_use_ca is not None else no_use_ca,
            mask_center=mask_center,
            learnable_prompt=learnable_prompt,
            use_sens_adj=use_sens_adj,
            use_coil_context=use_coil_context,
        )
        # NV-style graft ablation arm (k2_graft_v2.py): the second Soft-SENSE
        # map gets its own SME network, copy-initialised from the first.
        # OFF by default -- see the dual_sense_sme comment above.
        self.sens_net2 = None
        if self.dual_sense_sme:
            import copy as _copy
            self.sens_net2 = _copy.deepcopy(self.sens_net)
        # DC + denoiser in each cascade
        image_chans = 2 * num_adj_slices * num_sense_maps
        self.cascades = nn.ModuleList([
            PromptMRBlock(
                NormPromptUnet(
                    in_chans=image_chans,
                    out_chans=image_chans,
                    n_feat0=n_feat0,
                    feature_dim=feature_dim,
                    prompt_dim=prompt_dim,
                    len_prompt=len_prompt,
                    prompt_size=prompt_size,
                    n_enc_cab=n_enc_cab,
                    n_dec_cab=n_dec_cab,
                    n_skip_cab=n_skip_cab,
                    n_bottleneck_cab=n_bottleneck_cab,
                    no_use_ca=no_use_ca,
                    learnable_prompt=learnable_prompt,
                    adaptive_input=adaptive_input,
                    n_buffer=n_buffer,
                    n_history=n_history
                ),
                num_adj_slices=num_adj_slices,
                num_sense_maps=num_sense_maps,
            ) for _ in range(num_cascades)
        ])

    def components_to_explicit(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(
            x,
            "b (k adj) h w two -> b k adj h w two",
            k=self.num_sense_maps,
            adj=self.num_adj_slices,
        ).contiguous()

    def explicit_to_components(self, x: torch.Tensor) -> torch.Tensor:
        return rearrange(x, "b k adj h w two -> b (k adj) h w two").contiguous()

    def soft_sense_norm_regularizer(self, sens_maps: torch.Tensor) -> torch.Tensor:
        norm = complex_abs_sq(sens_maps).sum(dim=(1, 3))
        return (norm - 1.0).pow(2).mean()

    def soft_sense_tv_regularizer(self, sens_maps: torch.Tensor) -> torch.Tensor:
        tv = sens_maps.new_zeros(())
        if sens_maps.shape[-3] > 1:
            tv = tv + complex_abs_sq(sens_maps[:, :, :, :, 1:, :, :] - sens_maps[:, :, :, :, :-1, :, :]).mean()
        if sens_maps.shape[-2] > 1:
            tv = tv + complex_abs_sq(sens_maps[:, :, :, :, :, 1:, :] - sens_maps[:, :, :, :, :, :-1, :]).mean()
        return tv

    def soft_sense_map2_energy_ratio(self, sens_maps: torch.Tensor) -> torch.Tensor:
        if self.num_sense_maps < 2:
            return sens_maps.new_zeros(())
        energy = complex_abs_sq(sens_maps).sum(dim=(2, 3, 4, 5))
        total = energy.sum(dim=1).clamp_min(1e-8)
        return (energy[:, 1] / total).mean()

    def soft_sense_orth_regularizer(self, sens_maps: torch.Tensor) -> torch.Tensor:
        if self.num_sense_maps < 2:
            return sens_maps.new_zeros(())
        sens1 = sens_maps[:, 0]
        sens2 = sens_maps[:, 1]
        corr = complex_mul(complex_conj(sens1), sens2).sum(dim=2)
        corr_abs_sq = complex_abs_sq(corr)
        denom = (
            complex_abs_sq(sens1).sum(dim=2) * complex_abs_sq(sens2).sum(dim=2)
        ).clamp_min(1e-8)
        return (corr_abs_sq / denom).mean()

    def soft_sense_component2_energy_ratio(self, img_components: torch.Tensor) -> torch.Tensor:
        if self.num_sense_maps < 2:
            return img_components.new_zeros(())
        energy = complex_abs_sq(img_components).sum(dim=(2, 3, 4))
        total = energy.sum(dim=1).clamp_min(1e-8)
        return (energy[:, 1] / total).mean()

    def soft_sense_regularizers(
        self,
        sens_maps: torch.Tensor,
        img_components: torch.Tensor,
    ) -> dict:
        map2_ratio = self.soft_sense_map2_energy_ratio(sens_maps)
        component2_ratio = self.soft_sense_component2_energy_ratio(img_components)
        orth_reg = self.soft_sense_orth_regularizer(sens_maps)
        return {
            "soft_sense_norm_reg": self.soft_sense_norm_regularizer(sens_maps),
            "soft_sense_tv_reg": self.soft_sense_tv_regularizer(sens_maps),
            "soft_sense_map2_energy_reg": map2_ratio,
            "soft_sense_orth_reg": orth_reg,
            "soft_sense_component2_reg": component2_ratio,
            "soft_sense_map2_energy_ratio": map2_ratio,
            "soft_sense_component2_energy_ratio": component2_ratio,
        }

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: torch.Tensor,
        mask_type: Tuple[str] = ("cartesian",),
        use_checkpoint: bool = False,
        compute_sens_per_coil: bool = False, # can further reduce the memory usage
        return_diagnostics: bool = False,
    ) -> torch.Tensor:
        '''
        Args:
            masked_kspace: (bs, nc, h, w, 2) input k-space data
            mask: (bs, 1, h, w) or (bs, nc, h, w) mask
            num_low_frequencies: (bs) number of low frequencies
            mask_type: (str) mask type
            use_checkpoint: (bool) whether to use checkpoint for memory saving
            compute_sens_per_coil: (bool) whether to compute sensitivity maps per coil for memory saving
        '''

        if self.sens_net2 is not None:
            _sens1 = self.sens_net(masked_kspace, mask, num_low_frequencies, mask_type, compute_sens_per_coil)
            _sens2 = self.sens_net2(masked_kspace, mask, num_low_frequencies, mask_type, compute_sens_per_coil)
            sens_maps = torch.cat([_sens1, _sens2], dim=1)
        elif use_checkpoint:  # and self.training:
            sens_maps = torch.utils.checkpoint.checkpoint(
                 self.sens_net, masked_kspace, mask, num_low_frequencies, mask_type, compute_sens_per_coil,
                use_reentrant=False)
        else:
            sens_maps = self.sens_net(masked_kspace, mask, num_low_frequencies, mask_type, compute_sens_per_coil)

        img_zf = self.explicit_to_components(soft_sense_reduce(masked_kspace, sens_maps))
        img_pred = img_zf.clone()
        latent = img_zf.clone()
        history_feat = None

        for cascade in self.cascades:
            if use_checkpoint:  # and self.training:
                img_pred, latent, history_feat = torch.utils.checkpoint.checkpoint(
                    cascade, img_pred, img_zf, latent, mask, sens_maps, history_feat, use_reentrant=False)
            else:
                img_pred, latent, history_feat = cascade(img_pred, img_zf, latent, mask, sens_maps, history_feat)

        img_components = self.components_to_explicit(img_pred)
        soft_sense_regs = self.soft_sense_regularizers(sens_maps, img_components)

        # get central slice of RSS after summing Soft-SENSE components per coil
        center_components = img_components[:, :, self.center_slice]
        center_sens_maps = sens_maps[:, :, self.center_slice]
        component_coil_imgs = complex_mul(center_components.unsqueeze(2), center_sens_maps)
        center_coil_imgs = component_coil_imgs.sum(dim=1)
        img_pred = rss(complex_abs(center_coil_imgs), dim=1)
            
        # prepare for additional output
        img_zf = torch.chunk(masked_kspace, self.num_adj_slices, dim=1)[self.center_slice]
        img_zf = rss(complex_abs(ifft2c(img_zf)), dim=1)
        center_sens_maps = torch.view_as_complex(center_sens_maps.contiguous())

        output = {
            'img_pred': img_pred,
            'img_zf': img_zf,
            'sens_maps': center_sens_maps,
            **soft_sense_regs,
        }
        if return_diagnostics:
            diagnostic_output = {
                # Gauge-dependent latent components are intentionally not
                # exposed as physical images. These maps show each component's
                # magnitude contribution after multiplication by its maps.
                'component_contributions': rss(
                    complex_abs(component_coil_imgs), dim=2
                ),
                'component_magnitudes': complex_abs(center_components),
                # Physical counterfactual used by the M4Raw analysis: RSS
                # reconstruction after suppressing every component except K=1.
                'img_pred_component1_only': rss(
                    complex_abs(component_coil_imgs[:, 0]), dim=1
                ),
                # Used only for measured-sample residuals on prospective OCMR.
                'predicted_kspace': fft2c(center_coil_imgs),
            }
            if self.num_sense_maps >= 2:
                diagnostic_sens = sens_maps[:, :, self.center_slice]
                map_energy = complex_abs_sq(diagnostic_sens).sum(dim=2)
                diagnostic_output['map2_energy_map'] = (
                    map_energy[:, 1] / map_energy.sum(dim=1).clamp_min(1e-8)
                )
                component_energy = complex_abs_sq(center_components)
                diagnostic_output['component2_energy_map'] = (
                    component_energy[:, 1]
                    / component_energy.sum(dim=1).clamp_min(1e-8)
                )
                sens1 = diagnostic_sens[:, 0]
                sens2 = diagnostic_sens[:, 1]
                correlation = complex_mul(complex_conj(sens1), sens2).sum(dim=1)
                correlation_denominator = torch.sqrt(
                    complex_abs_sq(sens1).sum(dim=1)
                    * complex_abs_sq(sens2).sum(dim=1)
                ).clamp_min(1e-8)
                diagnostic_output['sensitivity_map_correlation'] = (
                    complex_abs(correlation) / correlation_denominator
                )
            else:
                empty_map = complex_abs(center_components[:, 0]).new_zeros(
                    center_components.shape[0],
                    center_components.shape[2],
                    center_components.shape[3],
                )
                diagnostic_output['map2_energy_map'] = empty_map
                diagnostic_output['component2_energy_map'] = empty_map.clone()
                diagnostic_output['sensitivity_map_correlation'] = empty_map.clone()
            output.update(diagnostic_output)
        return output


class SensitivityModel(nn.Module):

    def __init__(
        self,
        num_adj_slices: int,
        n_feat0: int,
        feature_dim: List[int],
        prompt_dim: List[int],
        len_prompt: List[int],
        prompt_size: List[int],
        n_enc_cab: List[int],
        n_dec_cab: List[int],
        n_skip_cab: List[int],
        n_bottleneck_cab: int,
        no_use_ca: bool = False,
        mask_center: bool = True,
        learnable_prompt=False,
        use_sens_adj: bool = True,
        use_coil_context: bool = True,
        num_sense_maps: int = 1,
    ):

        super().__init__()
        self.mask_center = mask_center
        self.num_adj_slices = num_adj_slices
        self.num_sense_maps = num_sense_maps
        self.use_sens_adj = use_sens_adj
        self.use_coil_context = use_coil_context and use_sens_adj
        sens_in_chans = 4*self.num_adj_slices if self.use_coil_context else 2*self.num_adj_slices if use_sens_adj else 2
        sens_out_chans = 2*self.num_adj_slices*self.num_sense_maps if use_sens_adj else 2*self.num_sense_maps
        self.norm_unet = NormPromptUnet(in_chans=sens_in_chans,
                                        out_chans=sens_out_chans,
                                        n_feat0=n_feat0,
                                        feature_dim=feature_dim,
                                        prompt_dim=prompt_dim,
                                        len_prompt=len_prompt,
                                        prompt_size=prompt_size,
                                        n_enc_cab=n_enc_cab,
                                        n_dec_cab=n_dec_cab,
                                        n_skip_cab=n_skip_cab,
                                        n_bottleneck_cab=n_bottleneck_cab,
                                        no_use_ca=no_use_ca,
                                        learnable_prompt=learnable_prompt,
                                        )
        self.kspace_acs_extractor = KspaceACSExtractor(mask_center)

    def coil_context(self, x: torch.Tensor) -> torch.Tensor:
        b, adj_coil, h, w, two = x.shape
        coil = adj_coil // self.num_adj_slices
        x = rearrange(x, 'b (adj coil) h w two -> b adj coil h w two', adj=self.num_adj_slices)
        context = torch.zeros(b, self.num_adj_slices, h, w, two, device=x.device, dtype=x.dtype)
        context[..., 0] = rss_complex(x, dim=2)
        return rearrange(
            context.unsqueeze(2).expand(-1, -1, coil, -1, -1, -1),
            'b adj coil h w two -> (b coil) adj h w two',
        )

    def chans_to_batch_dim(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        b = x.shape[0]
        if self.use_sens_adj:
            coil_context = self.coil_context(x) if self.use_coil_context else None
            x = rearrange(x, 'b (adj coil) h w two -> (b coil) adj h w two', adj=self.num_adj_slices)
            if coil_context is not None:
                x = torch.cat([x, coil_context], dim=1)
        else:
            x = rearrange(x, 'b adj_coil h w two -> (b adj_coil) 1 h w two')
        return x, b

    def batch_chans_to_chan_dim(self, x: torch.Tensor, batch_size: int) -> torch.Tensor:
        if self.use_sens_adj:
            x = rearrange(
                x,
                '(b coil) (k adj) h w two -> b k adj coil h w two',
                b=batch_size,
                k=self.num_sense_maps,
                adj=self.num_adj_slices,
            )
        else:
            x = rearrange(
                x,
                '(b adj coil) k h w two -> b k adj coil h w two',
                b=batch_size,
                adj=self.num_adj_slices,
                k=self.num_sense_maps,
            )

        return x

    def divide_root_sum_of_squares(self, x: torch.Tensor) -> torch.Tensor:

        b, adj_coil, h, w, two = x.shape
        coil = adj_coil//self.num_adj_slices
        x = x.view(b, self.num_adj_slices, coil, h, w, two)
        x = x / rss_complex(x, dim=2).unsqueeze(-1).unsqueeze(2)

        return x.view(b, adj_coil, h, w, two)

    def soft_sense_normalize(self, x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        if x.ndim != 7 or x.shape[-1] != 2:
            raise ValueError("Soft-SENSE maps must have shape (b, K, adj, coil, h, w, 2).")
        norm = complex_abs_sq(x).sum(dim=(1, 3)).clamp_min(eps * eps).sqrt()
        return x / norm[:, None, :, None, :, :, None]

    def compute_sens(self, model: nn.Module, images: torch.Tensor, compute_per_coil: bool) -> torch.Tensor:
        bc = images.shape[0]  # batch_size * n_coils
        if compute_per_coil:
            output = []
            for i in range(bc):
                output.append(model(images[i].unsqueeze(0))[0])
            output = torch.cat(output, dim=0)
        else:
            output = model(images)[0]
        return output

    def forward(
        self,
        masked_kspace: torch.Tensor,
        mask: torch.Tensor,
        num_low_frequencies: Optional[Union[int, torch.Tensor]] = None,
        mask_type: Tuple[str] = ("cartesian",),
        compute_per_coil: bool = False,
    ) -> torch.Tensor:

        masked_kspace_acs = self.kspace_acs_extractor(masked_kspace, mask, num_low_frequencies, mask_type)
        # convert to image space
        images, batches = self.chans_to_batch_dim(ifft2c(masked_kspace_acs))

        sens_maps = self.batch_chans_to_chan_dim(
            self.compute_sens(self.norm_unet, images, compute_per_coil), batches
        )
        return self.soft_sense_normalize(sens_maps)
