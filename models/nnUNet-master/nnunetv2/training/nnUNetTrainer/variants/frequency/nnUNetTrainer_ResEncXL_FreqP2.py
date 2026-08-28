import numpy as np
import torch
from torch import autocast, nn
from torch import distributed as dist

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
from nnunetv2.training.nnUNetTrainer.variants.loss.instance_losses import (
    CCDiceCELoss,
    ETRCStep3Loss,
    RCWeightedDiceCELoss,
)
from nnunetv2.training.nnUNetTrainer.variants.network_architecture.resencxl_freq_wrappers import (
    ResEncXLALCWrapper,
    ResEncXLALCFDCAWrapper,
    ResEncXLGatedALCWrapper,
    ResEncXLGatedALCStep2FullWrapper,
    ResEncXLALCLWAttnWrapper,
    ResEncXLALCLWXAttnWrapper,
)
from nnunetv2.utilities.collate_outputs import collate_outputs
from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
from nnunetv2.utilities.helpers import dummy_context
from nnunetv2.utilities.plans_handling.plans_handler import ConfigurationManager, PlansManager


class nnUNetTrainer_ResEncXL_P2_ALC(nnUNetTrainer):
    """
    P2 stage-1 trainer: ResEncXL + ALC-Lite.

    This trainer preserves the original nnU-Net segmentation loss and adds a
    lightweight regularization term for the high-frequency enhancement kernel.
    """

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.lambda_reg = 1e-4
        self._register_custom_log_keys("train_losses_seg", "train_losses_hf_reg")

    def _register_custom_log_keys(self, *keys: str) -> None:
        logging_store = self.logger.local_logger.my_fantastic_logging
        for key in keys:
            if key not in logging_store:
                logging_store[key] = []

    def plot_network_architecture(self):
        """
        Skip hiddenlayer tracing for custom hook-based wrappers.

        hiddenlayer internally traces the forward pass and can emit many
        TracerWarning messages for dynamic hook logic, while not affecting
        actual training quality.
        """
        self.print_to_log_file("Skipping network architecture plotting for custom ResEncXL variants.")

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        return ResEncXLALCWrapper(backbone=backbone, input_channels=num_input_channels)

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            outputs = self.network(data)
            seg_outputs = outputs["seg_outputs"]
            hf_reg_loss = outputs["hf_reg_loss"]
            seg_loss = self.loss(seg_outputs, target)
            loss = seg_loss + self.lambda_reg * hf_reg_loss

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        return {
            "loss": loss.detach().cpu().numpy(),
            "loss_seg": seg_loss.detach().cpu().numpy(),
            "loss_hf_reg": hf_reg_loss.detach().cpu().numpy(),
        }

    def on_train_epoch_end(self, train_outputs):
        outputs = collate_outputs(train_outputs)

        if self.is_ddp:
            losses_tr = [None for _ in range(dist.get_world_size())]
            losses_seg = [None for _ in range(dist.get_world_size())]
            losses_hf_reg = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(losses_tr, outputs["loss"])
            dist.all_gather_object(losses_seg, outputs["loss_seg"])
            dist.all_gather_object(losses_hf_reg, outputs["loss_hf_reg"])
            loss_here = np.vstack(losses_tr).mean()
            loss_seg_here = np.vstack(losses_seg).mean()
            loss_hf_reg_here = np.vstack(losses_hf_reg).mean()
        else:
            loss_here = np.mean(outputs["loss"])
            loss_seg_here = np.mean(outputs["loss_seg"])
            loss_hf_reg_here = np.mean(outputs["loss_hf_reg"])

        self.logger.log("train_losses", loss_here, self.current_epoch)
        self.logger.log("train_losses_seg", loss_seg_here, self.current_epoch)
        self.logger.log("train_losses_hf_reg", loss_hf_reg_here, self.current_epoch)


class nnUNetTrainer_ResEncXL_FreqP2_ALC(nnUNetTrainer_ResEncXL_P2_ALC):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_LWA(nnUNetTrainer_ResEncXL_P2_ALC):
    """
    E1 entrypoint: ResEncXL + ALC-Lite + local-window self-attention.
    """

    lwa_window_size = (4, 4, 4)
    lwa_num_heads = 4
    lwa_target_stage_indices = (2, 3, -1)

    def _do_i_compile(self):
        """
        Disable torch.compile for hook-based LWA wrapper.

        torch.compile/dynamo can trigger frequent graph breaks with dynamic
        hooks and window padding logic, which causes severe slowdowns and noisy
        warnings on server training.
        """
        return False

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        return ResEncXLALCLWAttnWrapper(
            backbone=backbone,
            input_channels=num_input_channels,
            window_size=nnUNetTrainer_ResEncXL_P2_ALC_LWA.lwa_window_size,
            num_heads=nnUNetTrainer_ResEncXL_P2_ALC_LWA.lwa_num_heads,
            target_stage_indices=nnUNetTrainer_ResEncXL_P2_ALC_LWA.lwa_target_stage_indices,
        )


class nnUNetTrainer_ResEncXL_FreqP2_ALC_LWA(nnUNetTrainer_ResEncXL_P2_ALC_LWA):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_LWA_XAttn(nnUNetTrainer_ResEncXL_P2_ALC_LWA):
    """
    E2 entrypoint: E1 + decoder-side local-window cross-attention.
    """

    # Decoder stages are zero-based over decoder.stages.
    # (2,) corresponds to "decoder stage 3" in one-based notation.
    xattn_decoder_stage_indices = (2,)

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        return ResEncXLALCLWXAttnWrapper(
            backbone=backbone,
            input_channels=num_input_channels,
            window_size=nnUNetTrainer_ResEncXL_P2_ALC_LWA_XAttn.lwa_window_size,
            num_heads=nnUNetTrainer_ResEncXL_P2_ALC_LWA_XAttn.lwa_num_heads,
            target_stage_indices=nnUNetTrainer_ResEncXL_P2_ALC_LWA_XAttn.lwa_target_stage_indices,
            decoder_xattn_stage_indices=nnUNetTrainer_ResEncXL_P2_ALC_LWA_XAttn.xattn_decoder_stage_indices,
        )


class nnUNetTrainer_ResEncXL_FreqP2_ALC_LWA_XAttn(nnUNetTrainer_ResEncXL_P2_ALC_LWA_XAttn):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE(nnUNetTrainer_ResEncXL_P2_ALC):
    """
    P2-1 + component-aware loss baseline.
    """

    cc_weight = 0.5
    min_component_voxels = 3
    # Speed-oriented cap: keep the objective behavior unchanged while reducing
    # expensive per-component loops on long-tail cases.
    max_components_per_class = 24

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._register_custom_log_keys("train_losses_segcc")

    def _build_loss(self):
        loss = CCDiceCELoss(
            has_regions=self.label_manager.has_regions,
            batch_dice=self.configuration_manager.batch_dice,
            ddp=self.is_ddp,
            ignore_label=self.label_manager.ignore_label,
            weight_ce=1.0,
            weight_dice=1.0,
            weight_cc=self.cc_weight,
            min_component_voxels=self.min_component_voxels,
            max_components_per_class=self.max_components_per_class,
        )

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2**i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        return loss

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            outputs = self.network(data)
            seg_outputs = outputs["seg_outputs"]
            hf_reg_loss = outputs["hf_reg_loss"]
            segcc_loss = self.loss(seg_outputs, target)
            loss = segcc_loss + self.lambda_reg * hf_reg_loss

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        return {
            "loss": loss.detach().cpu().numpy(),
            "loss_segcc": segcc_loss.detach().cpu().numpy(),
            "loss_hf_reg": hf_reg_loss.detach().cpu().numpy(),
        }

    def on_train_epoch_end(self, train_outputs):
        outputs = collate_outputs(train_outputs)

        if self.is_ddp:
            losses_tr = [None for _ in range(dist.get_world_size())]
            losses_segcc = [None for _ in range(dist.get_world_size())]
            losses_hf_reg = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(losses_tr, outputs["loss"])
            dist.all_gather_object(losses_segcc, outputs["loss_segcc"])
            dist.all_gather_object(losses_hf_reg, outputs["loss_hf_reg"])
            loss_here = np.vstack(losses_tr).mean()
            loss_segcc_here = np.vstack(losses_segcc).mean()
            loss_hf_reg_here = np.vstack(losses_hf_reg).mean()
        else:
            loss_here = np.mean(outputs["loss"])
            loss_segcc_here = np.mean(outputs["loss_segcc"])
            loss_hf_reg_here = np.mean(outputs["loss_hf_reg"])

        self.logger.log("train_losses", loss_here, self.current_epoch)
        # Keep legacy plotting keys in sync so progress.png updates each epoch.
        self.logger.log("train_losses_seg", loss_segcc_here, self.current_epoch)
        self.logger.log("train_losses_segcc", loss_segcc_here, self.current_epoch)
        self.logger.log("train_losses_hf_reg", loss_hf_reg_here, self.current_epoch)


class nnUNetTrainer_ResEncXL_FreqP2_ALC_CCDiceCE(nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE025(nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE):
    cc_weight = 0.25


class nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE050(nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE):
    cc_weight = 0.50


class nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE100(nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE):
    cc_weight = 1.00


class nnUNetTrainer_ResEncXL_FreqP2_ALC_CCDiceCE025(nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE025):
    pass


class nnUNetTrainer_ResEncXL_FreqP2_ALC_CCDiceCE050(nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE050):
    pass


class nnUNetTrainer_ResEncXL_FreqP2_ALC_CCDiceCE100(nnUNetTrainer_ResEncXL_P2_ALC_CCDiceCE100):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_FDCA(nnUNetTrainer_ResEncXL_P2_ALC):
    """
    P2-2 entrypoint: ResEncXL + ALC-Lite + FDCA-lite.
    """
    fdca_target_stage_indices = (2, 3, -1)
    fdca_reduction = 16
    fdca_residual_init = 0.1

    def _do_i_compile(self):
        # Hook-based FDCA wrapper is not compile-friendly.
        return False

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        return ResEncXLALCFDCAWrapper(
            backbone=backbone,
            input_channels=num_input_channels,
            target_stage_indices=nnUNetTrainer_ResEncXL_P2_ALC_FDCA.fdca_target_stage_indices,
            fdca_reduction=nnUNetTrainer_ResEncXL_P2_ALC_FDCA.fdca_reduction,
            fdca_residual_init=nnUNetTrainer_ResEncXL_P2_ALC_FDCA.fdca_residual_init,
        )


class nnUNetTrainer_ResEncXL_FreqP2_ALC_FDCA(nnUNetTrainer_ResEncXL_P2_ALC_FDCA):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_FDCA_AUX(nnUNetTrainer_ResEncXL_P2_ALC_FDCA):
    """
    Deprecated P2-3 entrypoint.

    Intentionally falls back to the stable P2-1 path (ResEncXL + ALC only).
    """
    pass


class nnUNetTrainer_ResEncXL_FreqP2_ALC_FDCA_AUX(nnUNetTrainer_ResEncXL_P2_ALC_FDCA_AUX):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_STEP2(nnUNetTrainer_ResEncXL_P2_ALC):
    """
    Step-2 low-risk retraining variant:
      - gated ALC integration
      - stronger FG sampling
      - RC-aware class-weighted DiceCE (lower-complexity)
    """

    gate_init = 0.01
    rc_label = 4
    rc_ce_weight = 2.0

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # More lesion-centric sampling for small/rare lesions.
        self.oversample_foreground_percent = 0.66
        self.probabilistic_oversampling = True
        self._register_custom_log_keys("train_losses_segcc", "train_alc_gate_alpha")

    def _do_i_compile(self):
        return False

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        return ResEncXLGatedALCWrapper(
            backbone=backbone,
            input_channels=num_input_channels,
            gate_init=nnUNetTrainer_ResEncXL_P2_ALC_STEP2.gate_init,
        )

    def _build_loss(self):
        n_cls = int(self.label_manager.num_segmentation_heads)
        rc_loss_channel_idx = self.rc_label
        if self.label_manager.has_regions:
            rc_loss_channel_idx = None
            for idx, region in enumerate(self.label_manager.foreground_regions):
                if isinstance(region, (tuple, list)):
                    if int(self.rc_label) in [int(v) for v in region]:
                        rc_loss_channel_idx = idx
                        break
                elif int(region) == int(self.rc_label):
                    rc_loss_channel_idx = idx
                    break
            if rc_loss_channel_idx is None:
                raise RuntimeError(
                    f"Cannot map RC raw label {self.rc_label} to region channel. "
                    f"foreground_regions={self.label_manager.foreground_regions}"
                )

        class_weights = [1.0] * n_cls
        if 0 <= rc_loss_channel_idx < n_cls:
            class_weights[rc_loss_channel_idx] = self.rc_ce_weight

        loss = RCWeightedDiceCELoss(
            has_regions=self.label_manager.has_regions,
            batch_dice=self.configuration_manager.batch_dice,
            ddp=self.is_ddp,
            ignore_label=self.label_manager.ignore_label,
            num_classes=n_cls,
            class_weights=class_weights,
            rc_label=rc_loss_channel_idx,
            rc_ce_weight=self.rc_ce_weight,
            weight_ce=1.0,
            weight_dice=1.0,
        )

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2**i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        return loss

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            outputs = self.network(data)
            seg_outputs = outputs["seg_outputs"]
            hf_reg_loss = outputs["hf_reg_loss"]
            segcc_loss = self.loss(seg_outputs, target)
            loss = segcc_loss + self.lambda_reg * hf_reg_loss
            gate_alpha = outputs.get("alc_gate_alpha", None)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        ret = {
            "loss": loss.detach().cpu().numpy(),
            "loss_segcc": segcc_loss.detach().cpu().numpy(),
            "loss_hf_reg": hf_reg_loss.detach().cpu().numpy(),
        }
        if gate_alpha is not None:
            ret["alc_gate_alpha"] = gate_alpha.detach().cpu().numpy()
        return ret

    def on_train_epoch_end(self, train_outputs):
        outputs = collate_outputs(train_outputs)

        if self.is_ddp:
            losses_tr = [None for _ in range(dist.get_world_size())]
            losses_segcc = [None for _ in range(dist.get_world_size())]
            losses_hf_reg = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(losses_tr, outputs["loss"])
            dist.all_gather_object(losses_segcc, outputs["loss_segcc"])
            dist.all_gather_object(losses_hf_reg, outputs["loss_hf_reg"])
            loss_here = np.vstack(losses_tr).mean()
            loss_segcc_here = np.vstack(losses_segcc).mean()
            loss_hf_reg_here = np.vstack(losses_hf_reg).mean()

            gate_here = None
            if "alc_gate_alpha" in outputs:
                gate_values = [None for _ in range(dist.get_world_size())]
                dist.all_gather_object(gate_values, outputs["alc_gate_alpha"])
                gate_here = float(np.vstack(gate_values).mean())
        else:
            loss_here = np.mean(outputs["loss"])
            loss_segcc_here = np.mean(outputs["loss_segcc"])
            loss_hf_reg_here = np.mean(outputs["loss_hf_reg"])
            gate_here = float(np.mean(outputs["alc_gate_alpha"])) if "alc_gate_alpha" in outputs else None

        self.logger.log("train_losses", loss_here, self.current_epoch)
        self.logger.log("train_losses_seg", loss_segcc_here, self.current_epoch)
        self.logger.log("train_losses_segcc", loss_segcc_here, self.current_epoch)
        self.logger.log("train_losses_hf_reg", loss_hf_reg_here, self.current_epoch)
        if gate_here is not None:
            self.logger.log("train_alc_gate_alpha", gate_here, self.current_epoch)


class nnUNetTrainer_ResEncXL_FreqP2_ALC_STEP2(nnUNetTrainer_ResEncXL_P2_ALC_STEP2):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_STEP2_FULL(nnUNetTrainer_ResEncXL_P2_ALC_STEP2):
    """
    Step-2 full variant (without CCDiceCE):
      - gated ALC
      - independent RC auxiliary head
      - ET/RC presence heads
      - RC-aware weighted DiceCE + aux losses
    """

    et_label = 3
    rc_label = 4
    rc_fuse_weight = 0.35
    lambda_rc_aux = 0.15
    lambda_presence_et = 0.05
    lambda_presence_rc = 0.08
    presence_pos_weight_et = 1.5
    presence_pos_weight_rc = 2.0

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._et_target_channel_idx = self._resolve_target_channel_index(self.et_label)
        self._rc_target_channel_idx = self._resolve_target_channel_index(self.rc_label)
        self._register_custom_log_keys(
            "train_loss_rc_aux",
            "train_loss_presence_et",
            "train_loss_presence_rc",
        )

    def _resolve_target_channel_index(self, raw_label: int) -> int:
        if self.label_manager.has_regions:
            regions = self.label_manager.foreground_regions
            for idx, region in enumerate(regions):
                if isinstance(region, (tuple, list)):
                    if int(raw_label) in [int(v) for v in region]:
                        return idx
                else:
                    if int(region) == int(raw_label):
                        return idx
            raise RuntimeError(
                f"Cannot map raw label {raw_label} to region channel. foreground_regions={regions}"
            )
        return int(raw_label)

    @staticmethod
    def _ensure_list(outputs):
        if isinstance(outputs, (list, tuple)):
            return list(outputs)
        return [outputs]

    @staticmethod
    def build_network_architecture(
        plans_manager: PlansManager,
        configuration_manager: ConfigurationManager,
        num_input_channels: int,
        num_output_channels: int,
        enable_deep_supervision: bool = True,
    ) -> nn.Module:
        backbone = get_network_from_plans(
            configuration_manager.network_arch_class_name,
            configuration_manager.network_arch_init_kwargs,
            configuration_manager.network_arch_init_kwargs_req_import,
            num_input_channels,
            num_output_channels,
            allow_init=True,
            deep_supervision=enable_deep_supervision,
        )
        return ResEncXLGatedALCStep2FullWrapper(
            backbone=backbone,
            input_channels=num_input_channels,
            num_output_channels=num_output_channels,
            gate_init=nnUNetTrainer_ResEncXL_P2_ALC_STEP2_FULL.gate_init,
            rc_label=-1,
            et_label=nnUNetTrainer_ResEncXL_P2_ALC_STEP2_FULL.et_label,
            rc_fuse_weight=nnUNetTrainer_ResEncXL_P2_ALC_STEP2_FULL.rc_fuse_weight,
        )

    def _binary_soft_dice_loss(self, logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum(dim=(1, 2, 3, 4))
        denom = probs.sum(dim=(1, 2, 3, 4)) + target.sum(dim=(1, 2, 3, 4))
        dice = (2.0 * intersection + eps) / (denom + eps)
        return 1.0 - dice.mean()

    def _rc_aux_loss(self, rc_aux_outputs, target) -> torch.Tensor:
        rc_aux_list = self._ensure_list(rc_aux_outputs)
        tgt_list = target if isinstance(target, list) else [target]
        if len(tgt_list) == 1 and len(rc_aux_list) > 1:
            tgt_list = [tgt_list[0] for _ in range(len(rc_aux_list))]

        losses = []
        ds_weights = np.array([1 / (2**i) for i in range(len(rc_aux_list))], dtype=np.float32)
        if len(ds_weights) > 1:
            ds_weights[-1] = 0.0
            ds_weights = ds_weights / max(ds_weights.sum(), 1e-8)
        else:
            ds_weights[:] = 1.0

        for i, (rc_logit, tgt_i) in enumerate(zip(rc_aux_list, tgt_list)):
            if self.label_manager.has_regions:
                rc_target = tgt_i[:, self._rc_target_channel_idx : self._rc_target_channel_idx + 1].float()
            else:
                rc_target = (tgt_i[:, 0:1] == self.rc_label).float()
            bce = torch.nn.functional.binary_cross_entropy_with_logits(rc_logit, rc_target)
            dice = self._binary_soft_dice_loss(rc_logit, rc_target)
            losses.append((bce + dice) * float(ds_weights[i]))

        if not losses:
            return rc_aux_list[0].new_tensor(0.0)
        return torch.stack(losses).sum()

    def _presence_targets(self, target) -> tuple[torch.Tensor, torch.Tensor]:
        tgt_main = target[0] if isinstance(target, list) else target
        if self.label_manager.has_regions:
            et_present = (tgt_main[:, self._et_target_channel_idx] > 0.5).any(dim=(1, 2, 3)).float().unsqueeze(1)
            rc_present = (tgt_main[:, self._rc_target_channel_idx] > 0.5).any(dim=(1, 2, 3)).float().unsqueeze(1)
        else:
            gt = tgt_main[:, 0]
            et_present = (gt == self.et_label).any(dim=(1, 2, 3)).float().unsqueeze(1)
            rc_present = (gt == self.rc_label).any(dim=(1, 2, 3)).float().unsqueeze(1)
        return et_present, rc_present

    def _presence_loss(self, logits: torch.Tensor, target: torch.Tensor, pos_weight: float) -> torch.Tensor:
        pw = torch.tensor([pos_weight], dtype=logits.dtype, device=logits.device)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, target, pos_weight=pw)

    def train_step(self, batch: dict) -> dict:
        data = batch["data"]
        target = batch["target"]

        data = data.to(self.device, non_blocking=True)
        if isinstance(target, list):
            target = [i.to(self.device, non_blocking=True) for i in target]
        else:
            target = target.to(self.device, non_blocking=True)

        self.optimizer.zero_grad(set_to_none=True)

        with autocast(self.device.type, enabled=True) if self.device.type == "cuda" else dummy_context():
            outputs = self.network(data)
            seg_outputs = outputs["seg_outputs"]
            rc_aux_outputs = outputs["rc_aux_outputs"]
            presence_logits = outputs["presence_logits"]
            hf_reg_loss = outputs["hf_reg_loss"]

            seg_loss = self.loss(seg_outputs, target)
            rc_aux_loss = self._rc_aux_loss(rc_aux_outputs, target)

            et_present_tgt, rc_present_tgt = self._presence_targets(target)
            et_presence_loss = self._presence_loss(
                logits=presence_logits["et"],
                target=et_present_tgt,
                pos_weight=self.presence_pos_weight_et,
            )
            rc_presence_loss = self._presence_loss(
                logits=presence_logits["rc"],
                target=rc_present_tgt,
                pos_weight=self.presence_pos_weight_rc,
            )

            loss = (
                seg_loss
                + self.lambda_rc_aux * rc_aux_loss
                + self.lambda_presence_et * et_presence_loss
                + self.lambda_presence_rc * rc_presence_loss
                + self.lambda_reg * hf_reg_loss
            )
            gate_alpha = outputs.get("alc_gate_alpha", None)

        if self.grad_scaler is not None:
            self.grad_scaler.scale(loss).backward()
            self.grad_scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.grad_scaler.step(self.optimizer)
            self.grad_scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 12)
            self.optimizer.step()

        ret = {
            "loss": loss.detach().cpu().numpy(),
            "loss_seg": seg_loss.detach().cpu().numpy(),
            "loss_rc_aux": rc_aux_loss.detach().cpu().numpy(),
            "loss_presence_et": et_presence_loss.detach().cpu().numpy(),
            "loss_presence_rc": rc_presence_loss.detach().cpu().numpy(),
            "loss_hf_reg": hf_reg_loss.detach().cpu().numpy(),
        }
        if gate_alpha is not None:
            ret["alc_gate_alpha"] = gate_alpha.detach().cpu().numpy()
        return ret

    def on_train_epoch_end(self, train_outputs):
        outputs = collate_outputs(train_outputs)

        if self.is_ddp:
            world = dist.get_world_size()
            gathers = {}
            for k in (
                "loss",
                "loss_seg",
                "loss_rc_aux",
                "loss_presence_et",
                "loss_presence_rc",
                "loss_hf_reg",
            ):
                buf = [None for _ in range(world)]
                dist.all_gather_object(buf, outputs[k])
                gathers[k] = np.vstack(buf).mean()

            gate_here = None
            if "alc_gate_alpha" in outputs:
                buf = [None for _ in range(world)]
                dist.all_gather_object(buf, outputs["alc_gate_alpha"])
                gate_here = float(np.vstack(buf).mean())
        else:
            gathers = {
                "loss": np.mean(outputs["loss"]),
                "loss_seg": np.mean(outputs["loss_seg"]),
                "loss_rc_aux": np.mean(outputs["loss_rc_aux"]),
                "loss_presence_et": np.mean(outputs["loss_presence_et"]),
                "loss_presence_rc": np.mean(outputs["loss_presence_rc"]),
                "loss_hf_reg": np.mean(outputs["loss_hf_reg"]),
            }
            gate_here = float(np.mean(outputs["alc_gate_alpha"])) if "alc_gate_alpha" in outputs else None

        self.logger.log("train_losses", gathers["loss"], self.current_epoch)
        self.logger.log("train_losses_seg", gathers["loss_seg"], self.current_epoch)
        self.logger.log("train_losses_hf_reg", gathers["loss_hf_reg"], self.current_epoch)
        self.logger.log("train_loss_rc_aux", gathers["loss_rc_aux"], self.current_epoch)
        self.logger.log("train_loss_presence_et", gathers["loss_presence_et"], self.current_epoch)
        self.logger.log("train_loss_presence_rc", gathers["loss_presence_rc"], self.current_epoch)
        if gate_here is not None:
            self.logger.log("train_alc_gate_alpha", gate_here, self.current_epoch)


class nnUNetTrainer_ResEncXL_FreqP2_ALC_STEP2_FULL(nnUNetTrainer_ResEncXL_P2_ALC_STEP2_FULL):
    pass


class nnUNetTrainer_ResEncXL_P2_ALC_STEP3(nnUNetTrainer_ResEncXL_P2_ALC_STEP2_FULL):
    """
    Step-3 loss optimization (lightweight):
      - ET component-aware term (ET only, capped components)
      - RC focal-Tversky
      - RC lightweight boundary term
      - class-weighted DiceCE backbone

    Keeps STEP2_FULL architecture (gated ALC + RC aux + presence heads),
    while replacing segmentation objective with step-3 optimized loss.
    """

    # reduce auxiliary branch dominance; focus on segmentation objective.
    lambda_rc_aux = 0.10
    lambda_presence_et = 0.03
    lambda_presence_rc = 0.05

    # step-3 segmentation-loss terms
    weight_et_component = 0.12
    weight_rc_focal_tversky = 0.25
    weight_rc_boundary = 0.05
    et_min_component_voxels = 6
    et_max_components = 8
    tversky_alpha = 0.4
    tversky_beta = 0.6
    tversky_gamma = 1.33

    def __init__(
        self,
        plans: dict,
        configuration: str,
        fold: int,
        dataset_json: dict,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._register_custom_log_keys("train_losses_segstep3")

    def _build_loss(self):
        n_cls = int(self.label_manager.num_segmentation_heads)
        class_weights = [1.0] * n_cls
        if n_cls > self._rc_target_channel_idx:
            class_weights[self._rc_target_channel_idx] = self.rc_ce_weight

        loss = ETRCStep3Loss(
            has_regions=self.label_manager.has_regions,
            batch_dice=self.configuration_manager.batch_dice,
            ddp=self.is_ddp,
            ignore_label=self.label_manager.ignore_label,
            num_classes=n_cls,
            et_channel_idx=self._et_target_channel_idx,
            rc_channel_idx=self._rc_target_channel_idx,
            class_weights=class_weights,
            rc_ce_weight=self.rc_ce_weight,
            weight_ce=1.0,
            weight_dice=1.0,
            weight_et_component=self.weight_et_component,
            weight_rc_focal_tversky=self.weight_rc_focal_tversky,
            weight_rc_boundary=self.weight_rc_boundary,
            et_min_component_voxels=self.et_min_component_voxels,
            et_max_components=self.et_max_components,
            tversky_alpha=self.tversky_alpha,
            tversky_beta=self.tversky_beta,
            tversky_gamma=self.tversky_gamma,
        )

        if self.enable_deep_supervision:
            deep_supervision_scales = self._get_deep_supervision_scales()
            weights = np.array([1 / (2**i) for i in range(len(deep_supervision_scales))])
            if self.is_ddp and not self._do_i_compile():
                weights[-1] = 1e-6
            else:
                weights[-1] = 0
            weights = weights / weights.sum()
            loss = DeepSupervisionWrapper(loss, weights)
        return loss

    def train_step(self, batch: dict) -> dict:
        ret = super().train_step(batch)
        # keep a dedicated key for step-3 seg objective tracking
        if "loss_seg" in ret:
            ret["loss_segstep3"] = ret["loss_seg"]
        return ret

    def on_train_epoch_end(self, train_outputs):
        super().on_train_epoch_end(train_outputs)
        outputs = collate_outputs(train_outputs)
        if "loss_segstep3" not in outputs:
            return
        if self.is_ddp:
            buf = [None for _ in range(dist.get_world_size())]
            dist.all_gather_object(buf, outputs["loss_segstep3"])
            segstep3 = np.vstack(buf).mean()
        else:
            segstep3 = np.mean(outputs["loss_segstep3"])
        self.logger.log("train_losses_segstep3", segstep3, self.current_epoch)


class nnUNetTrainer_ResEncXL_FreqP2_ALC_STEP3(nnUNetTrainer_ResEncXL_P2_ALC_STEP3):
    pass
