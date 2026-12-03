import torch
from data import transforms
from pl_modules import MriModule
from typing import List, Optional
from pathlib import Path
import copy 
import os
from mri_utils import SSIMLoss
import torch.nn.functional as F
import importlib

def get_model_class(module_name, class_name="PromptMR"):
    """
    Dynamically imports the specified module and retrieves the class.

    Args:
        module_name (str): The module to import (e.g., 'model.m1', 'model.m2').
        class_name (str): The class to retrieve from the module (default: 'PromptMR').

    Returns:
        type: The imported class.
    """
    module = importlib.import_module(module_name)
    model_class = getattr(module, class_name)
    return model_class

class PromptMrModule(MriModule):

    def __init__(
        self,
        num_cascades: int = 12,
        num_adj_slices: int = 5,
        n_feat0: int = 48,
        feature_dim: List[int] = [72,96,120],
        prompt_dim: List[int] = [24,48,72],
        sens_n_feat0: int = 24,
        sens_feature_dim: List[int] = [36,48,60],
        sens_prompt_dim: List[int] = [12,24,36],
        len_prompt: List[int] = [5,5,5],
        prompt_size: List[int] = [64,32,16],
        n_enc_cab: List[int] = [2,3,3],
        n_dec_cab: List[int] = [2,2,3],
        n_skip_cab: List[int] = [1,1,1],
        n_bottleneck_cab: int = 3,
        no_use_ca: bool = False,
        learnable_prompt: bool = False,
        adaptive_input: bool = True,
        n_buffer: int = 4,
        n_history: int = 0,
        use_sens_adj: bool = True,
        use_coil_context: bool = True,
        num_sense_maps: int = 1,
        dual_sense_sme: bool = False,
        sens_update_after: Optional[List[int]] = None,
        soft_sense_norm_reg_weight: float = 0.0,
        soft_sense_tv_reg_weight: float = 0.0,
        soft_sense_map2_energy_weight: float = 0.0,
        soft_sense_orth_reg_weight: float = 0.0,
        soft_sense_component2_weight: float = 0.0,
        model_version: str = "promptmr_v2",
        lr: float = 0.0002,
        lr_step_size: int = 11,
        lr_gamma: float = 0.1,
        weight_decay: float = 0.01,
        use_checkpoint: bool = False,
        compute_sens_per_coil: bool = False,
        predict_with_diagnostics: bool = False,
        initialization_reference_path: Optional[str] = None,
        **kwargs,
    ):
        """
        Args:
            num_cascades: Number of cascades (i.e., layers) for variational network.
            num_adj_slices: Number of adjacent slices.
            n_feat0: Number of top-level feature channels for PromptUnet.
            feature_dim: feature dim for each level in PromptUnet.
            prompt_dim: prompt dim for each level in PromptUnet.
            sens_n_feat0: Number of top-level feature channels for sense map
                estimation PromptUnet in PromptMR.
            sens_feature_dim: feature dim for each level in PromptUnet for
                sensitivity map estimation (SME) network.
            sens_prompt_dim: prompt dim for each level in PromptUnet in
                sensitivity map estimation (SME) network.
            len_prompt: number of prompt component in each level.
            prompt_size: prompt spatial size.
            n_enc_cab: number of CABs (channel attention Blocks) in DownBlock.
            n_dec_cab: number of CABs (channel attention Blocks) in UpBlock.
            n_skip_cab: number of CABs (channel attention Blocks) in SkipBlock.
            n_bottleneck_cab: number of CABs (channel attention Blocks) in BottleneckBlock.
            no_use_ca: not using channel attention.
            learnable_prompt: whether to set the prompt as learnable parameters.
            adaptive_input: whether to use adaptive input.
            n_buffer: number of buffer in adaptive input.
            n_history: number of historical feature aggregation, should be less than num_cascades.
            use_sens_adj: whether to use adjacent sensitivity map estimation.
            use_coil_context: whether SME appends RSS context from all coils to each coil sample.
            num_sense_maps: number of Soft-SENSE image components/maps.
            sens_update_after: reserved compatibility flag; C1 keeps iterative sensitivity updates disabled.
            soft_sense_norm_reg_weight: Weight for sum_{k,c} |S_{k,c}|^2 close to 1.
            soft_sense_tv_reg_weight: Weight for spatial smoothness of Soft-SENSE maps.
            soft_sense_map2_energy_weight: Weight for the second sensitivity map energy ratio.
            soft_sense_orth_reg_weight: Weight for cross-map coil-space orthogonality.
            soft_sense_component2_weight: Weight for the second image component energy ratio.
            model_version: model version. Default is "promptmr_v2".
            lr: Learning rate.
            lr_step_size: Learning rate step size.
            lr_gamma: Learning rate gamma decay.
            weight_decay: Parameter for penalizing weights norm.
            use_checkpoint: Whether to use checkpointing to trade compute for GPU memory.
            compute_sens_per_coil: (bool) whether to compute sensitivity maps per coil for memory saving
        """
        super().__init__(**kwargs)
        self.save_hyperparameters()

        self.num_cascades = num_cascades
        self.num_adj_slices = num_adj_slices

        self.n_feat0 = n_feat0
        self.feature_dim = feature_dim
        self.prompt_dim = prompt_dim

        self.sens_n_feat0 = sens_n_feat0
        self.sens_feature_dim = sens_feature_dim
        self.sens_prompt_dim = sens_prompt_dim

        self.len_prompt = len_prompt
        self.prompt_size = prompt_size
        self.n_enc_cab = n_enc_cab
        self.n_dec_cab = n_dec_cab
        self.n_skip_cab = n_skip_cab
        self.n_bottleneck_cab = n_bottleneck_cab

        self.no_use_ca = no_use_ca

        self.learnable_prompt = learnable_prompt
        self.adaptive_input = adaptive_input
        self.n_buffer = n_buffer
        self.n_history = n_history
        self.use_sens_adj = use_sens_adj
        self.use_coil_context = use_coil_context
        self.num_sense_maps = num_sense_maps
        self.dual_sense_sme = bool(dual_sense_sme)
        self.sens_update_after = [] if sens_update_after is None else sens_update_after
        self.soft_sense_norm_reg_weight = float(soft_sense_norm_reg_weight)
        self.soft_sense_tv_reg_weight = float(soft_sense_tv_reg_weight)
        self.soft_sense_map2_energy_weight = float(soft_sense_map2_energy_weight)
        self.soft_sense_orth_reg_weight = float(soft_sense_orth_reg_weight)
        self.soft_sense_component2_weight = float(soft_sense_component2_weight)
        # two flags for reducing memory usage
        self.use_checkpoint = use_checkpoint
        self.compute_sens_per_coil = compute_sens_per_coil
        self.predict_with_diagnostics = bool(predict_with_diagnostics)
        self.initialization_reference_path = initialization_reference_path
        
        self.lr = lr
        self.lr_step_size = lr_step_size
        self.lr_gamma = lr_gamma
        self.weight_decay = weight_decay

        self.model_version = model_version
        PromptMR = get_model_class(f"models.{model_version}")  # Dynamically get the model class
        
        self.promptmr = PromptMR(
            num_cascades=self.num_cascades,
            num_adj_slices=self.num_adj_slices,
            n_feat0=self.n_feat0,
            feature_dim = self.feature_dim,
            prompt_dim = self.prompt_dim,
            sens_n_feat0=self.sens_n_feat0,
            sens_feature_dim = self.sens_feature_dim,
            sens_prompt_dim = self.sens_prompt_dim,
            len_prompt = self.len_prompt,
            prompt_size = self.prompt_size,
            n_enc_cab = self.n_enc_cab,
            n_dec_cab = self.n_dec_cab,
            n_skip_cab = self.n_skip_cab,
            n_bottleneck_cab = self.n_bottleneck_cab,
            no_use_ca=self.no_use_ca,
            learnable_prompt = learnable_prompt,
            n_history = self.n_history,
            n_buffer = self.n_buffer,
            adaptive_input = self.adaptive_input,
            use_sens_adj = self.use_sens_adj,
            use_coil_context = self.use_coil_context,
            num_sense_maps = self.num_sense_maps,
            dual_sense_sme = self.dual_sense_sme,
        )

        # --- 参数量自检（防止「配置写进了没人读的文件」这类空跑） -------------
        # EXPECTED_PARAMS_M / EXPECTED_PARAMS_TOL 由 run_exp.sh 经 preflight 写入环境变量。
        # 不设置则不校验，仅打印一行自述，保证日志本身能证明跑了什么。
        _total = sum(p.numel() for p in self.promptmr.parameters()) / 1e6
        print(
            f"[PromptMrModule] params={_total:.3f}M cascades={self.num_cascades} "
            f"feature_dim={self.feature_dim} prompt_dim={self.prompt_dim} "
            f"num_sense_maps={self.num_sense_maps} dual_sense_sme={self.dual_sense_sme}",
            flush=True,
        )
        _expect = os.environ.get("EXPECTED_PARAMS_M")
        if _expect:
            _tol = float(os.environ.get("EXPECTED_PARAMS_TOL", "0.5"))
            _exp = float(_expect)
            if abs(_total - _exp) > _tol:
                raise RuntimeError(
                    f"参数量校验失败：实际 {_total:.3f}M，期望 {_exp:.3f}M ± {_tol}M。\n"
                    f"说明这一跑的架构配置与预期不符（常见原因：改动写进了没有被 --config 加载的文件）。"
                )

        self.loss = SSIMLoss()
        if initialization_reference_path:
            reference = torch.load(Path(initialization_reference_path), map_location="cpu", weights_only=True)
            if "state_dict" in reference:
                reference = reference["state_dict"]
            current = self.state_dict()
            matched = {
                name: tensor
                for name, tensor in reference.items()
                if name in current and tuple(tensor.shape) == tuple(current[name].shape)
            }
            if not matched:
                raise ValueError(
                    f"No common-shaped parameters found in initialization reference: "
                    f"{initialization_reference_path}"
                )
            self.load_state_dict(matched, strict=False)
            self.initialization_reference_matched_tensors = len(matched)
        self.soft_sense_reg_weights = {
            "soft_sense_norm_reg": self.soft_sense_norm_reg_weight,
            "soft_sense_tv_reg": self.soft_sense_tv_reg_weight,
            "soft_sense_map2_energy_reg": self.soft_sense_map2_energy_weight,
            "soft_sense_orth_reg": self.soft_sense_orth_reg_weight,
            "soft_sense_component2_reg": self.soft_sense_component2_weight,
        }

    def configure_optimizers(self):

        optim = torch.optim.AdamW(
            self.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        # step lr scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(
            optim, self.lr_step_size, self.lr_gamma
        )
        return [optim], [scheduler]
    
    def forward(self, masked_kspace, mask, num_low_frequencies, mask_type="cartesian", use_checkpoint=False, compute_sens_per_coil=False, return_diagnostics=False):
        return self.promptmr(
            masked_kspace,
            mask,
            num_low_frequencies,
            mask_type,
            use_checkpoint=use_checkpoint,
            compute_sens_per_coil=compute_sens_per_coil,
            return_diagnostics=return_diagnostics,
        )

    def soft_sense_regularization_loss(self, output_dict):
        total = output_dict["img_pred"].new_zeros(())
        for name, weight in self.soft_sense_reg_weights.items():
            reg = output_dict.get(name)
            if reg is None:
                continue
            weighted_reg = float(weight) * reg
            total = total + weighted_reg
            self.log(f"train_loss/{name}", weighted_reg, prog_bar=False)
        return total

    def training_step(self, batch, batch_idx):
        output_dict = self(batch.masked_kspace, batch.mask, batch.num_low_frequencies, batch.mask_type,
                           use_checkpoint=self.use_checkpoint, compute_sens_per_coil=self.compute_sens_per_coil)
        output = output_dict['img_pred']
        target, output = transforms.center_crop_to_smallest(
            batch.target, output)

        recon_loss = self.loss(
            output.unsqueeze(1), target.unsqueeze(1), data_range=batch.max_value
        )
        reg_loss = self.soft_sense_regularization_loss(output_dict)
        loss = recon_loss + reg_loss
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_loss/recon_ssim", recon_loss, prog_bar=False)
        self.log("train_loss/soft_sense_total", reg_loss, prog_bar=False)
        self.log("train/soft_sense_map2_energy_ratio", output_dict["soft_sense_map2_energy_ratio"], prog_bar=False)
        self.log("train/soft_sense_component2_energy_ratio", output_dict["soft_sense_component2_energy_ratio"], prog_bar=False)
        self.log("train/soft_sense_orth_reg", output_dict["soft_sense_orth_reg"], prog_bar=False)

        ##! raise error if loss is nan
        if not torch.isfinite(loss):
            raise ValueError(f'non-finite loss on {batch.fname} of slice {batch.slice_num}')
        return loss

    #def on_after_backward(self):
    #    if self.global_step % self.trainer.log_every_n_steps ==0:
    #        grad_norm = torch.nn.utils.get_total_norm(
    #            [p.grad for p in self.promptmr.parameters() if p.grad is not None]
    #        )
    #        self.log("grad_norm", grad_norm)

    def on_after_backward(self):
        gradients = [
            parameter.grad
            for parameter in self.promptmr.parameters()
            if parameter.grad is not None
        ]
        if not gradients:
            return
        # Measuring with clip_grad_norm_(max_norm=inf) is unsafe: when one
        # gradient overflows, its internal inf/inf scaling can turn every
        # gradient into NaN before Lightning performs the configured clip.
        # get_total_norm is non-mutating and lets us stop before corrupting an
        # optimizer step or checkpoint.
        grad_norm = torch.nn.utils.get_total_norm(gradients)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError(
                f"non-finite gradient norm on {self.global_step=}; "
                "optimizer step was not applied"
            )
        if self.global_step % self.trainer.log_every_n_steps == 0:
            self.log("grad_norm", grad_norm)
    def validation_step(self, batch, batch_idx):

        output_dict = self(batch.masked_kspace, batch.mask, batch.num_low_frequencies, batch.mask_type,
                           compute_sens_per_coil=self.compute_sens_per_coil)
        output = output_dict['img_pred']
        img_zf = output_dict['img_zf']
        target, output = transforms.center_crop_to_smallest(
            batch.target, output)
        _, img_zf = transforms.center_crop_to_smallest(
            batch.target, img_zf)
        val_loss = self.loss(
                output.unsqueeze(1), target.unsqueeze(1), data_range=batch.max_value
            )
        cc = batch.masked_kspace.shape[1]
        centered_coil_ksp_visual = torch.log10(1e-10+torch.view_as_complex(batch.masked_kspace[:,cc//2]).abs())
        sens_maps = output_dict['sens_maps']
        if sens_maps.ndim == 5:
            centered_sens_maps_visual = sens_maps[:, 0, sens_maps.shape[2] // 2].abs()
        else:
            centered_sens_maps_visual = sens_maps[:, cc//self.num_adj_slices//2].abs()
        return {
            "batch_idx": batch_idx,
            "fname": batch.fname,
            "slice_num": batch.slice_num,
            "max_value": batch.max_value,
            "img_zf":   img_zf,
            "mask": centered_coil_ksp_visual, 
            "sens_maps": centered_sens_maps_visual,
            "output": output,
            "target": target,
            "loss": val_loss,
        }

    def predict_step(self, batch, batch_idx, dataloader_idx=0):
        output_dict = self(
            batch.masked_kspace,
            batch.mask,
            batch.num_low_frequencies,
            batch.mask_type,
            compute_sens_per_coil=self.compute_sens_per_coil,
            return_diagnostics=self.predict_with_diagnostics,
        )
        output = output_dict['img_pred']

        crop_size = batch.crop_size 
        crop_size = [crop_size[0][0], crop_size[1][0]] # if batch_size>1
        # detect FLAIR 203
        if output.shape[-1] < crop_size[1]:
            crop_size = (output.shape[-1], output.shape[-1])
        output = transforms.center_crop(output, crop_size)

        num_slc = batch.num_slc
        prediction = {
            'output': output.cpu(), 
            'slice_num': batch.slice_num, 
            'fname': batch.fname,
            'num_slc': num_slc,
            'num_t': batch.num_t,
        }
        if self.predict_with_diagnostics:
            prediction.update(
                {
                    "img_zf": output_dict["img_zf"].detach().cpu(),
                    "component_contributions": output_dict[
                        "component_contributions"
                    ].detach().cpu(),
                    "component_magnitudes": output_dict[
                        "component_magnitudes"
                    ].detach().cpu(),
                    "img_pred_component1_only": output_dict[
                        "img_pred_component1_only"
                    ].detach().cpu(),
                    "map2_energy_map": output_dict["map2_energy_map"].detach().cpu(),
                    "component2_energy_map": output_dict[
                        "component2_energy_map"
                    ].detach().cpu(),
                    "sensitivity_map_correlation": output_dict[
                        "sensitivity_map_correlation"
                    ].detach().cpu(),
                    "soft_sense_map2_energy_ratio": output_dict[
                        "soft_sense_map2_energy_ratio"
                    ].detach().reshape(1).cpu(),
                    "soft_sense_component2_energy_ratio": output_dict[
                        "soft_sense_component2_energy_ratio"
                    ].detach().reshape(1).cpu(),
                    "soft_sense_orth_reg": output_dict[
                        "soft_sense_orth_reg"
                    ].detach().reshape(1).cpu(),
                }
            )
        return prediction
        
