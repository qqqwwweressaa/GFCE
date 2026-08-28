import numpy as np
import torch
from scipy import ndimage
from torch import nn
import torch.nn.functional as F

from nnunetv2.training.loss.compound_losses import DC_and_BCE_loss, DC_and_CE_loss
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.training.loss.robust_ce_loss import RobustCrossEntropyLoss


class CCDiceCELoss(nn.Module):
    """
    DiceCE + component-aware Dice term.

    The additional component term averages soft-Dice over GT connected
    components, making each lesion instance contribute more explicitly than a
    pure voxel-volume-weighted objective.
    """

    def __init__(
        self,
        has_regions: bool,
        batch_dice: bool,
        ddp: bool,
        ignore_label: int | None,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
        weight_cc: float = 0.5,
        min_component_voxels: int = 3,
        max_components_per_class: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.has_regions = has_regions
        self.ignore_label = ignore_label
        self.weight_cc = weight_cc
        self.min_component_voxels = min_component_voxels
        self.max_components_per_class = max_components_per_class
        self.eps = eps

        if has_regions:
            self.base_loss = DC_and_BCE_loss(
                {},
                {
                    "batch_dice": batch_dice,
                    "do_bg": True,
                    "smooth": 1e-5,
                    "ddp": ddp,
                },
                weight_ce=weight_ce,
                weight_dice=weight_dice,
                use_ignore_label=ignore_label is not None,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
        else:
            self.base_loss = DC_and_CE_loss(
                {
                    "batch_dice": batch_dice,
                    "smooth": 1e-5,
                    "do_bg": False,
                    "ddp": ddp,
                },
                {},
                weight_ce=weight_ce,
                weight_dice=weight_dice,
                ignore_label=ignore_label,
                dice_class=MemoryEfficientSoftDiceLoss,
            )

    @staticmethod
    def _build_structure(ndim: int) -> np.ndarray:
        connectivity = 2 if ndim == 3 else 1
        return ndimage.generate_binary_structure(ndim, connectivity)

    def _extract_component_masks(self, binary_mask: np.ndarray) -> list[np.ndarray]:
        if binary_mask.sum() < self.min_component_voxels:
            return []
        labeled, n_comp = ndimage.label(binary_mask, structure=self._build_structure(binary_mask.ndim))
        if n_comp == 0:
            return []

        component_sizes = ndimage.sum(binary_mask, labeled, index=np.arange(1, n_comp + 1))
        sorted_ids = np.argsort(component_sizes)[::-1]
        masks: list[np.ndarray] = []
        for idx in sorted_ids[: self.max_components_per_class]:
            comp_id = int(idx + 1)
            comp_size = int(component_sizes[idx])
            if comp_size < self.min_component_voxels:
                continue
            masks.append(labeled == comp_id)
        return masks

    def _component_dice_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits) if self.has_regions else torch.softmax(logits, dim=1)
        bsz, n_channels = probs.shape[:2]
        comp_losses: list[torch.Tensor] = []

        for b in range(bsz):
            if self.has_regions:
                # region training: target is one-hot region map, optional ignore in last channel
                target_b = target[b]
                num_region_channels = n_channels
                if self.ignore_label is not None and target_b.shape[0] == n_channels + 1:
                    target_b = target_b[:-1]
                for c in range(min(num_region_channels, target_b.shape[0])):
                    gt_mask_np = target_b[c].detach().cpu().numpy() > 0.5
                    component_masks = self._extract_component_masks(gt_mask_np)
                    if not component_masks:
                        continue
                    pred_map = probs[b, c]
                    for comp_mask_np in component_masks:
                        comp_mask = torch.from_numpy(comp_mask_np).to(pred_map.device, dtype=pred_map.dtype)
                        intersection = (pred_map * comp_mask).sum()
                        dice = (2.0 * intersection + self.eps) / (
                            pred_map.sum() + comp_mask.sum() + self.eps
                        )
                        comp_losses.append(1.0 - dice)
            else:
                # class training: target is label map in channel 0
                gt_labels = target[b, 0].detach().cpu().numpy()
                for c in range(1, n_channels):
                    gt_mask_np = gt_labels == c
                    component_masks = self._extract_component_masks(gt_mask_np)
                    if not component_masks:
                        continue
                    pred_map = probs[b, c]
                    for comp_mask_np in component_masks:
                        comp_mask = torch.from_numpy(comp_mask_np).to(pred_map.device, dtype=pred_map.dtype)
                        intersection = (pred_map * comp_mask).sum()
                        dice = (2.0 * intersection + self.eps) / (
                            pred_map.sum() + comp_mask.sum() + self.eps
                        )
                        comp_losses.append(1.0 - dice)

        if not comp_losses:
            return logits.new_tensor(0.0)
        return torch.stack(comp_losses).mean()

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        base = self.base_loss(net_output, target)
        if self.weight_cc <= 0:
            return base
        cc_loss = self._component_dice_loss(net_output, target)
        return base + self.weight_cc * cc_loss


class RCWeightedCCDiceCELoss(CCDiceCELoss):
    """
    CCDiceCE variant with class-weighted CE and RC-upweighted component term.

    Designed for class training (not region training). For BraTS-MET labels:
      0=bg, 1=NETC, 2=SNFH, 3=ET, 4=RC
    """

    def __init__(
        self,
        has_regions: bool,
        batch_dice: bool,
        ddp: bool,
        ignore_label: int | None,
        num_classes: int,
        class_weights: list[float] | None = None,
        rc_label: int = 4,
        rc_cc_multiplier: float = 1.8,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
        weight_cc: float = 0.5,
        min_component_voxels: int = 3,
        max_components_per_class: int = 64,
        eps: float = 1e-6,
    ):
        super().__init__(
            has_regions=has_regions,
            batch_dice=batch_dice,
            ddp=ddp,
            ignore_label=ignore_label,
            weight_ce=weight_ce,
            weight_dice=weight_dice,
            weight_cc=weight_cc,
            min_component_voxels=min_component_voxels,
            max_components_per_class=max_components_per_class,
            eps=eps,
        )
        self.num_classes = int(num_classes)
        self.rc_label = int(rc_label)
        self.rc_cc_multiplier = float(rc_cc_multiplier)

        if class_weights is None:
            class_weights = [1.0] * self.num_classes
            if self.num_classes > self.rc_label:
                class_weights[self.rc_label] = 1.5
        if len(class_weights) != self.num_classes:
            raise ValueError(
                f"class_weights length mismatch: expected {self.num_classes}, got {len(class_weights)}"
            )
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32), persistent=True)

        if not self.has_regions:
            ce_kwargs = {}
            if ignore_label is not None:
                ce_kwargs["ignore_index"] = ignore_label
            self.base_loss.ce = RobustCrossEntropyLoss(weight=self.class_weights, **ce_kwargs)

    def _component_dice_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.has_regions:
            return super()._component_dice_loss(logits, target)

        probs = torch.softmax(logits, dim=1)
        bsz, n_channels = probs.shape[:2]
        comp_losses: list[torch.Tensor] = []

        for b in range(bsz):
            gt_labels = target[b, 0].detach().cpu().numpy()
            for c in range(1, n_channels):
                gt_mask_np = gt_labels == c
                component_masks = self._extract_component_masks(gt_mask_np)
                if not component_masks:
                    continue
                pred_map = probs[b, c]
                class_multiplier = self.rc_cc_multiplier if c == self.rc_label else 1.0
                for comp_mask_np in component_masks:
                    comp_mask = torch.from_numpy(comp_mask_np).to(pred_map.device, dtype=pred_map.dtype)
                    intersection = (pred_map * comp_mask).sum()
                    dice = (2.0 * intersection + self.eps) / (pred_map.sum() + comp_mask.sum() + self.eps)
                    comp_losses.append(class_multiplier * (1.0 - dice))

        if not comp_losses:
            return logits.new_tensor(0.0)
        return torch.stack(comp_losses).mean()


class RCWeightedDiceCELoss(nn.Module):
    """
    Lower-complexity alternative for STEP2:
      - Keep standard DiceCE objective
      - Apply class-weighted CE to emphasize RC class
      - No connected-component loops
    """

    def __init__(
        self,
        has_regions: bool,
        batch_dice: bool,
        ddp: bool,
        ignore_label: int | None,
        num_classes: int,
        class_weights: list[float] | None = None,
        rc_label: int = 4,
        rc_ce_weight: float = 1.5,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
    ):
        super().__init__()
        self.has_regions = has_regions
        self.num_classes = int(num_classes)
        self.rc_label = int(rc_label)

        if class_weights is None:
            class_weights = [1.0] * self.num_classes
            if self.num_classes > self.rc_label:
                class_weights[self.rc_label] = float(rc_ce_weight)
        if len(class_weights) != self.num_classes:
            raise ValueError(
                f"class_weights length mismatch: expected {self.num_classes}, got {len(class_weights)}"
            )
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32), persistent=True)

        if has_regions:
            self.base_loss = DC_and_BCE_loss(
                {},
                {
                    "batch_dice": batch_dice,
                    "do_bg": True,
                    "smooth": 1e-5,
                    "ddp": ddp,
                },
                weight_ce=weight_ce,
                weight_dice=weight_dice,
                use_ignore_label=ignore_label is not None,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
        else:
            self.base_loss = DC_and_CE_loss(
                {
                    "batch_dice": batch_dice,
                    "smooth": 1e-5,
                    "do_bg": False,
                    "ddp": ddp,
                },
                {},
                weight_ce=weight_ce,
                weight_dice=weight_dice,
                ignore_label=ignore_label,
                dice_class=MemoryEfficientSoftDiceLoss,
            )
            ce_kwargs = {}
            if ignore_label is not None:
                ce_kwargs["ignore_index"] = ignore_label
            self.base_loss.ce = RobustCrossEntropyLoss(weight=self.class_weights, **ce_kwargs)

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.has_regions:
            return self.base_loss(net_output, target)

        # Region training path (multi-label): apply channel-wise BCE weighting.
        # This makes RC weighting effective for region-mode datasets.
        if self.base_loss.use_ignore_label:
            if target.dtype == torch.bool:
                mask = ~target[:, -1:]
            else:
                mask = (1 - target[:, -1:]).bool()
            target_regions = target[:, :-1]
        else:
            target_regions = target
            mask = None

        dc_loss = self.base_loss.dc(net_output, target_regions, loss_mask=mask)
        target_regions = target_regions.float()

        bce_map = F.binary_cross_entropy_with_logits(net_output, target_regions, reduction="none")
        ch_weights = self.class_weights.view(1, -1, 1, 1, 1).to(dtype=bce_map.dtype, device=bce_map.device)
        bce_map = bce_map * ch_weights

        if mask is not None:
            # Broadcast mask from [B,1,D,H,W] to channel dimension.
            bce_loss = (bce_map * mask).sum() / torch.clamp(mask.sum(), min=1e-8)
        else:
            bce_loss = bce_map.mean()

        return self.base_loss.weight_ce * bce_loss + self.base_loss.weight_dice * dc_loss


class ETRCStep3Loss(nn.Module):
    """
    Step-3 lightweight loss (no full CCDiceCE):
      - Base: RCWeightedDiceCE
      - ET lightweight component term (ET only, capped components)
      - RC focal-Tversky term
      - RC lightweight boundary term
    """

    def __init__(
        self,
        has_regions: bool,
        batch_dice: bool,
        ddp: bool,
        ignore_label: int | None,
        num_classes: int,
        et_channel_idx: int,
        rc_channel_idx: int,
        class_weights: list[float] | None = None,
        rc_ce_weight: float = 1.8,
        weight_ce: float = 1.0,
        weight_dice: float = 1.0,
        weight_et_component: float = 0.12,
        weight_rc_focal_tversky: float = 0.25,
        weight_rc_boundary: float = 0.05,
        et_min_component_voxels: int = 6,
        et_max_components: int = 8,
        tversky_alpha: float = 0.4,
        tversky_beta: float = 0.6,
        tversky_gamma: float = 1.33,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.has_regions = has_regions
        self.et_channel_idx = int(et_channel_idx)
        self.rc_channel_idx = int(rc_channel_idx)
        self.weight_et_component = float(weight_et_component)
        self.weight_rc_focal_tversky = float(weight_rc_focal_tversky)
        self.weight_rc_boundary = float(weight_rc_boundary)
        self.et_min_component_voxels = int(et_min_component_voxels)
        self.et_max_components = int(et_max_components)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_gamma = float(tversky_gamma)
        self.eps = float(eps)

        self.base_loss = RCWeightedDiceCELoss(
            has_regions=has_regions,
            batch_dice=batch_dice,
            ddp=ddp,
            ignore_label=ignore_label,
            num_classes=num_classes,
            class_weights=class_weights,
            rc_label=rc_channel_idx,
            rc_ce_weight=rc_ce_weight,
            weight_ce=weight_ce,
            weight_dice=weight_dice,
        )

    def _extract_binary_target(self, target: torch.Tensor, channel_idx: int) -> torch.Tensor:
        if self.has_regions:
            return target[:, channel_idx : channel_idx + 1].float()
        return (target[:, 0:1] == channel_idx).float()

    def _extract_channel_prob(self, net_output: torch.Tensor, channel_idx: int) -> torch.Tensor:
        if self.has_regions:
            probs = torch.sigmoid(net_output)
        else:
            probs = torch.softmax(net_output, dim=1)
        return probs[:, channel_idx : channel_idx + 1]

    def _focal_tversky_loss(self, prob: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        axes = (1, 2, 3, 4)
        tp = (prob * target).sum(dim=axes)
        fp = (prob * (1.0 - target)).sum(dim=axes)
        fn = ((1.0 - prob) * target).sum(dim=axes)
        tversky = (tp + self.eps) / (tp + self.tversky_alpha * fp + self.tversky_beta * fn + self.eps)
        loss = torch.pow((1.0 - tversky).clamp(min=0.0), self.tversky_gamma)
        return loss.mean()

    @staticmethod
    def _binary_boundary_map(x: torch.Tensor) -> torch.Tensor:
        # lightweight differentiable-ish boundary proxy
        dil = F.max_pool3d(x, kernel_size=3, stride=1, padding=1)
        ero = -F.max_pool3d(-x, kernel_size=3, stride=1, padding=1)
        return (dil - ero).clamp(min=0.0)

    def _rc_boundary_loss(self, rc_prob: torch.Tensor, rc_target: torch.Tensor) -> torch.Tensor:
        pb = self._binary_boundary_map(rc_prob)
        gb = self._binary_boundary_map(rc_target)
        return torch.mean(torch.abs(pb - gb))

    @staticmethod
    def _build_structure(ndim: int) -> np.ndarray:
        connectivity = 2 if ndim == 3 else 1
        return ndimage.generate_binary_structure(ndim, connectivity)

    def _et_component_loss(self, et_prob: torch.Tensor, et_target: torch.Tensor) -> torch.Tensor:
        # ET-only and heavily capped to keep complexity low
        comp_losses: list[torch.Tensor] = []
        bsz = et_prob.shape[0]
        for b in range(bsz):
            gt_np = et_target[b, 0].detach().cpu().numpy() > 0.5
            if int(gt_np.sum()) < self.et_min_component_voxels:
                continue
            labeled, n_comp = ndimage.label(gt_np, structure=self._build_structure(gt_np.ndim))
            if n_comp <= 0:
                continue
            sizes = ndimage.sum(gt_np, labeled, index=np.arange(1, n_comp + 1))
            order = np.argsort(sizes)[::-1][: self.et_max_components]
            pred_map = et_prob[b, 0]
            for idx in order:
                comp_id = int(idx + 1)
                comp_size = int(sizes[idx])
                if comp_size < self.et_min_component_voxels:
                    continue
                comp_mask_np = labeled == comp_id
                comp_mask = torch.from_numpy(comp_mask_np).to(pred_map.device, dtype=pred_map.dtype)
                inter = (pred_map * comp_mask).sum()
                d = (2.0 * inter + self.eps) / (pred_map.sum() + comp_mask.sum() + self.eps)
                comp_losses.append(1.0 - d)
        if not comp_losses:
            return et_prob.new_tensor(0.0)
        return torch.stack(comp_losses).mean()

    def forward(self, net_output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        base = self.base_loss(net_output, target)
        et_prob = self._extract_channel_prob(net_output, self.et_channel_idx)
        rc_prob = self._extract_channel_prob(net_output, self.rc_channel_idx)
        et_tgt = self._extract_binary_target(target, self.et_channel_idx)
        rc_tgt = self._extract_binary_target(target, self.rc_channel_idx)

        et_comp = self._et_component_loss(et_prob, et_tgt) if self.weight_et_component > 0 else base.new_tensor(0.0)
        rc_ft = (
            self._focal_tversky_loss(rc_prob, rc_tgt) if self.weight_rc_focal_tversky > 0 else base.new_tensor(0.0)
        )
        rc_bd = self._rc_boundary_loss(rc_prob, rc_tgt) if self.weight_rc_boundary > 0 else base.new_tensor(0.0)

        return base + self.weight_et_component * et_comp + self.weight_rc_focal_tversky * rc_ft + self.weight_rc_boundary * rc_bd
