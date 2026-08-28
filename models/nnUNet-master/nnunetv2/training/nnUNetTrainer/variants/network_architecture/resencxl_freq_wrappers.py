from typing import Any
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.variants.network_architecture.freq_modules import (
    ALCLite3D,
    FDCALite3D,
    LocalWindowCrossAttention3D,
    LocalWindowSelfAttention3D,
)


class ResEncXLALCWrapper(nn.Module):
    """
    Stage-1 P2 wrapper.

    The wrapper keeps the original ResEncXL backbone intact and only prepends a
    lightweight high-frequency enhancement module. During training it returns a
    dict so the custom trainer can access the regularization term. During eval
    and inference it returns the plain nnU-Net-compatible segmentation output.
    """

    def __init__(self, backbone: nn.Module, input_channels: int):
        super().__init__()
        self.backbone = backbone
        self.alc = ALCLite3D(input_channels)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            backbone = super().__getattr__("backbone")
            return getattr(backbone, name)

    def _forward_backbone(self, x: torch.Tensor) -> Any:
        x = self.alc(x)
        return self.backbone(x)

    def forward(self, x: torch.Tensor):
        seg_outputs = self._forward_backbone(x)
        if self.training:
            return {
                "seg_outputs": seg_outputs,
                "aux_output": None,
                "hf_reg_loss": self.alc.regularization_loss(),
            }
        return seg_outputs


class ResEncXLGatedALCWrapper(ResEncXLALCWrapper):
    """
    ALC wrapper with learnable residual gate.

    Forward path:
      x_alc = ALC(x)
      x_mix = x + alpha * (x_alc - x), alpha in [0, 1]

    Starting with a small alpha makes optimization closer to baseline at the
    beginning of training and gradually lets ALC contribute when useful.
    """

    def __init__(self, backbone: nn.Module, input_channels: int, gate_init: float = 0.01):
        super().__init__(backbone=backbone, input_channels=input_channels)
        gate_init = float(gate_init)
        gate_init = min(max(gate_init, 1e-4), 1.0 - 1e-4)
        logit = torch.log(torch.tensor(gate_init / (1.0 - gate_init), dtype=torch.float32))
        self.gate_logit = nn.Parameter(logit)

    def _forward_backbone(self, x: torch.Tensor) -> Any:
        x_alc = self.alc(x)
        alpha = torch.sigmoid(self.gate_logit)
        x_mix = x + alpha * (x_alc - x)
        return self.backbone(x_mix)

    def forward(self, x: torch.Tensor):
        seg_outputs = self._forward_backbone(x)
        if self.training:
            return {
                "seg_outputs": seg_outputs,
                "aux_output": None,
                "hf_reg_loss": self.alc.regularization_loss(),
                "alc_gate_alpha": torch.sigmoid(self.gate_logit),
            }
        return seg_outputs


class ResEncXLGatedALCStep2FullWrapper(ResEncXLGatedALCWrapper):
    """
    Full step-2 wrapper with:
      - gated ALC input mixing
      - RC auxiliary sigmoid head (independent binary branch)
      - ET/RC presence heads (patch-level existence prediction)

    The wrapper keeps nnU-Net compatibility by returning plain segmentation
    outputs in eval mode (with RC-logit fusion) and a dict in training mode.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_channels: int,
        num_output_channels: int,
        gate_init: float = 0.01,
        rc_label: int = 4,
        et_label: int = 3,
        rc_fuse_weight: float = 0.35,
    ):
        super().__init__(backbone=backbone, input_channels=input_channels, gate_init=gate_init)
        self.num_output_channels = int(num_output_channels)
        self.rc_label = int(rc_label)
        self.et_label = int(et_label)
        self.rc_fuse_weight = float(rc_fuse_weight)

        self.rc_aux_head = nn.Conv3d(self.num_output_channels, 1, kernel_size=1, bias=True)
        self.presence_et_head = nn.Linear(self.num_output_channels, 1, bias=True)
        self.presence_rc_head = nn.Linear(self.num_output_channels, 1, bias=True)

    @staticmethod
    def _to_output_list(seg_outputs: Any) -> List[torch.Tensor]:
        if isinstance(seg_outputs, (list, tuple)):
            return list(seg_outputs)
        return [seg_outputs]

    @staticmethod
    def _from_output_list(reference: Any, outputs: Sequence[torch.Tensor]) -> Any:
        if isinstance(reference, tuple):
            return tuple(outputs)
        if isinstance(reference, list):
            return list(outputs)
        return outputs[0]

    def _build_aux_outputs(self, seg_outputs: Any) -> Dict[str, Any]:
        seg_list = self._to_output_list(seg_outputs)
        rc_aux_list = [self.rc_aux_head(s) for s in seg_list]
        main_seg = seg_list[0]
        pooled = F.adaptive_avg_pool3d(main_seg, output_size=1).flatten(1)
        et_presence_logit = self.presence_et_head(pooled)
        rc_presence_logit = self.presence_rc_head(pooled)
        return {
            "rc_aux_outputs": self._from_output_list(seg_outputs, rc_aux_list),
            "presence_logits": {
                "et": et_presence_logit,
                "rc": rc_presence_logit,
            },
        }

    def _fuse_rc_logits(self, seg_outputs: Any, rc_aux_outputs: Any) -> Any:
        seg_list = self._to_output_list(seg_outputs)
        rc_list = self._to_output_list(rc_aux_outputs)
        fused: List[torch.Tensor] = []

        for seg_i, rc_i in zip(seg_list, rc_list):
            rc_idx = self.rc_label if self.rc_label >= 0 else seg_i.shape[1] + self.rc_label
            if rc_idx < 0 or rc_idx >= seg_i.shape[1]:
                fused.append(seg_i)
                continue
            seg_fused = seg_i.clone()
            seg_fused[:, rc_idx : rc_idx + 1] = (
                seg_fused[:, rc_idx : rc_idx + 1] + self.rc_fuse_weight * rc_i
            )
            fused.append(seg_fused)
        return self._from_output_list(seg_outputs, fused)

    def forward(self, x: torch.Tensor):
        seg_outputs = self._forward_backbone(x)
        aux = self._build_aux_outputs(seg_outputs)
        if self.training:
            return {
                "seg_outputs": seg_outputs,
                "aux_output": None,
                "hf_reg_loss": self.alc.regularization_loss(),
                "alc_gate_alpha": torch.sigmoid(self.gate_logit),
                **aux,
            }
        return self._fuse_rc_logits(seg_outputs=seg_outputs, rc_aux_outputs=aux["rc_aux_outputs"])


class ResEncXLALCLWAttnWrapper(ResEncXLALCWrapper):
    """
    Stage-1.5 wrapper: ResEncXL + ALC-Lite + local-window self-attention hooks.

    This wrapper keeps the original backbone implementation untouched and injects
    local-window self-attention at selected encoder stages via forward hooks.
    Default targets correspond to:
      - encoder stage 3
      - encoder stage 4
      - bottleneck (last encoder stage)
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_channels: int,
        window_size: Tuple[int, int, int] = (4, 4, 4),
        num_heads: int = 4,
        target_stage_indices: Tuple[int, ...] = (2, 3, -1),
    ):
        super().__init__(backbone=backbone, input_channels=input_channels)
        self.window_size = tuple(int(i) for i in window_size)
        self.num_heads = int(num_heads)
        self.target_stage_indices = tuple(int(i) for i in target_stage_indices)

        self._hook_handles: List[Any] = []
        self._stage_name_to_key: Dict[str, str] = {}
        self._applied_stage_names: List[str] = []
        self.stage_attn = nn.ModuleDict()
        self._register_stage_hooks()

    @staticmethod
    def _module_key(stage_name: str) -> str:
        return stage_name.replace(".", "__")

    def _get_encoder_stage_names(self) -> List[str]:
        stage_by_index = {}
        for name, _ in self.backbone.named_modules():
            parts = name.split(".")
            if len(parts) == 3 and parts[0] == "encoder" and parts[1] == "stages" and parts[2].isdigit():
                stage_by_index[int(parts[2])] = name
        return [stage_by_index[i] for i in sorted(stage_by_index.keys())]

    def _resolve_target_stage_names(self) -> List[str]:
        stage_names = self._get_encoder_stage_names()
        if len(stage_names) == 0:
            return []

        resolved = []
        total = len(stage_names)
        for idx in self.target_stage_indices:
            mapped_idx = total + idx if idx < 0 else idx
            if 0 <= mapped_idx < total:
                resolved.append(stage_names[mapped_idx])

        dedup = []
        for n in resolved:
            if n not in dedup:
                dedup.append(n)
        return dedup

    def _select_num_heads(self, channels: int) -> int:
        if channels % self.num_heads == 0:
            return self.num_heads
        for h in range(min(self.num_heads, channels), 0, -1):
            if channels % h == 0:
                return h
        return 1

    @staticmethod
    def _infer_stage_channels(stage_module: nn.Module) -> int | None:
        channels = None
        for m in stage_module.modules():
            if isinstance(m, nn.Conv3d):
                channels = m.out_channels
        return channels

    def _build_attn_module(self, stage_name: str, channels: int, device: torch.device | None = None) -> nn.Module:
        num_heads = self._select_num_heads(channels)
        module = LocalWindowSelfAttention3D(
            channels=channels,
            num_heads=num_heads,
            window_size=self.window_size,
        )
        if device is not None:
            module = module.to(device=device)
        key = self._module_key(stage_name)
        self.stage_attn[key] = module
        self._stage_name_to_key[stage_name] = key
        return module

    def _get_attn_module(self, stage_name: str, output: torch.Tensor) -> nn.Module:
        key = self._stage_name_to_key.get(stage_name)
        if key is not None and key in self.stage_attn:
            return self.stage_attn[key]
        return self._build_attn_module(stage_name=stage_name, channels=output.shape[1], device=output.device)

    def _make_stage_hook(self, stage_name: str):
        key = self._stage_name_to_key.get(stage_name)

        def _hook(_module, _inputs, output):
            if not torch.is_tensor(output):
                return output
            if key is not None and key in self.stage_attn:
                attn_module = self.stage_attn[key]
            else:
                attn_module = self._get_attn_module(stage_name, output)
            return attn_module(output)

        return _hook

    def _register_stage_hooks(self) -> None:
        if len(self._hook_handles) > 0:
            return

        modules_by_name = dict(self.backbone.named_modules())
        target_names = self._resolve_target_stage_names()
        for stage_name in target_names:
            stage_module = modules_by_name.get(stage_name)
            if stage_module is None:
                continue
            channels = self._infer_stage_channels(stage_module)
            if channels is not None:
                self._build_attn_module(stage_name=stage_name, channels=channels, device=None)
            handle = stage_module.register_forward_hook(self._make_stage_hook(stage_name))
            self._hook_handles.append(handle)
            self._applied_stage_names.append(stage_name)

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles = []
        self._applied_stage_names = []

    def _forward_backbone(self, x: torch.Tensor) -> Any:
        return super()._forward_backbone(x)


class ResEncXLALCLWXAttnWrapper(ResEncXLALCLWAttnWrapper):
    """
    Stage-2 wrapper: E1 + decoder-side local-window cross-attention.

    Cross-attention is injected at selected decoder stages via hooks. Encoder
    stage outputs are cached as skip candidates and matched by spatial size.
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_channels: int,
        window_size: Tuple[int, int, int] = (4, 4, 4),
        num_heads: int = 4,
        target_stage_indices: Tuple[int, ...] = (2, 3, -1),
        decoder_xattn_stage_indices: Tuple[int, ...] = (2,),
    ):
        super().__init__(
            backbone=backbone,
            input_channels=input_channels,
            window_size=window_size,
            num_heads=num_heads,
            target_stage_indices=target_stage_indices,
        )
        self.decoder_xattn_stage_indices = tuple(int(i) for i in decoder_xattn_stage_indices)
        self.encoder_feature_cache: Dict[str, torch.Tensor] = {}
        self.decoder_xattn = nn.ModuleDict()
        self._encoder_cache_hook_handles: List[Any] = []
        self._decoder_xattn_hook_handles: List[Any] = []

        self._register_encoder_cache_hooks()
        self._register_decoder_xattn_hooks()

    def _get_decoder_stage_names(self) -> List[str]:
        stage_by_index = {}
        for name, _ in self.backbone.named_modules():
            parts = name.split(".")
            if len(parts) == 3 and parts[0] == "decoder" and parts[1] == "stages" and parts[2].isdigit():
                stage_by_index[int(parts[2])] = name
        return [stage_by_index[i] for i in sorted(stage_by_index.keys())]

    def _resolve_decoder_target_stage_names(self) -> List[str]:
        stage_names = self._get_decoder_stage_names()
        if len(stage_names) == 0:
            return []

        resolved = []
        total = len(stage_names)
        for idx in self.decoder_xattn_stage_indices:
            mapped_idx = total + idx if idx < 0 else idx
            if 0 <= mapped_idx < total:
                resolved.append(stage_names[mapped_idx])

        dedup = []
        for n in resolved:
            if n not in dedup:
                dedup.append(n)
        return dedup

    def _register_encoder_cache_hooks(self) -> None:
        if len(self._encoder_cache_hook_handles) > 0:
            return
        modules_by_name = dict(self.backbone.named_modules())
        for stage_name in self._get_encoder_stage_names():
            stage_module = modules_by_name.get(stage_name)
            if stage_module is None:
                continue

            def _make_cache_hook(name: str):
                def _cache_hook(_module, _inputs, output):
                    if torch.is_tensor(output):
                        self.encoder_feature_cache[name] = output
                    return output

                return _cache_hook

            handle = stage_module.register_forward_hook(_make_cache_hook(stage_name))
            self._encoder_cache_hook_handles.append(handle)

    @staticmethod
    def _feature_shape_distance(a: torch.Tensor, b: torch.Tensor) -> int:
        return abs(a.shape[2] - b.shape[2]) + abs(a.shape[3] - b.shape[3]) + abs(a.shape[4] - b.shape[4])

    def _select_encoder_feature(self, decoder_feat: torch.Tensor) -> torch.Tensor | None:
        if len(self.encoder_feature_cache) == 0:
            return None
        candidates = list(self.encoder_feature_cache.values())
        best = min(candidates, key=lambda t: self._feature_shape_distance(t, decoder_feat))
        if best.shape[2:] != decoder_feat.shape[2:]:
            best = F.interpolate(best, size=decoder_feat.shape[2:], mode="trilinear", align_corners=False)
        return best

    def _xattn_module_key(self, decoder_stage_name: str) -> str:
        return decoder_stage_name.replace(".", "__")

    def _get_or_build_xattn_module(
        self,
        decoder_stage_name: str,
        query_channels: int,
        kv_channels: int,
        device: torch.device,
    ) -> nn.Module:
        key = self._xattn_module_key(decoder_stage_name)
        if key in self.decoder_xattn:
            return self.decoder_xattn[key]

        num_heads = self._select_num_heads(query_channels)
        module = LocalWindowCrossAttention3D(
            query_channels=query_channels,
            kv_channels=kv_channels,
            num_heads=num_heads,
            window_size=self.window_size,
        ).to(device=device)
        self.decoder_xattn[key] = module
        return module

    def _make_decoder_xattn_hook(self, stage_name: str):
        def _hook(_module, _inputs, output):
            if not torch.is_tensor(output):
                return output
            encoder_feat = self._select_encoder_feature(output)
            if encoder_feat is None:
                return output
            xattn_module = self._get_or_build_xattn_module(
                decoder_stage_name=stage_name,
                query_channels=output.shape[1],
                kv_channels=encoder_feat.shape[1],
                device=output.device,
            )
            return xattn_module(output, encoder_feat)

        return _hook

    def _register_decoder_xattn_hooks(self) -> None:
        if len(self._decoder_xattn_hook_handles) > 0:
            return
        modules_by_name = dict(self.backbone.named_modules())
        for stage_name in self._resolve_decoder_target_stage_names():
            stage_module = modules_by_name.get(stage_name)
            if stage_module is None:
                continue
            handle = stage_module.register_forward_hook(self._make_decoder_xattn_hook(stage_name))
            self._decoder_xattn_hook_handles.append(handle)

    def remove_hooks(self) -> None:
        for h in self._encoder_cache_hook_handles:
            h.remove()
        for h in self._decoder_xattn_hook_handles:
            h.remove()
        self._encoder_cache_hook_handles = []
        self._decoder_xattn_hook_handles = []
        self.encoder_feature_cache = {}
        super().remove_hooks()

    def _forward_backbone(self, x: torch.Tensor) -> Any:
        self.encoder_feature_cache = {}
        return super()._forward_backbone(x)


class ResEncXLALCFDCAWrapper(ResEncXLALCWrapper):
    """
    P2-2 wrapper: ResEncXL + ALC-Lite + FDCA-lite on deep encoder stages.

    FDCA-lite is injected via forward hooks at selected encoder stages
    (default: stage3/stage4/bottleneck equivalents).
    """

    def __init__(
        self,
        backbone: nn.Module,
        input_channels: int,
        target_stage_indices: Tuple[int, ...] = (2, 3, -1),
        fdca_reduction: int = 16,
        fdca_residual_init: float = 0.1,
    ):
        super().__init__(backbone=backbone, input_channels=input_channels)
        self.target_stage_indices = tuple(int(i) for i in target_stage_indices)
        self.fdca_reduction = int(fdca_reduction)
        self.fdca_residual_init = float(fdca_residual_init)

        self._hook_handles: List[Any] = []
        self.stage_fdca = nn.ModuleDict()
        self._stage_name_to_key: Dict[str, str] = {}
        self._applied_stage_names: List[str] = []

        self._register_stage_hooks()

    @staticmethod
    def _module_key(stage_name: str) -> str:
        return stage_name.replace(".", "__")

    def _get_encoder_stage_names(self) -> List[str]:
        stage_by_index = {}
        for name, _ in self.backbone.named_modules():
            parts = name.split(".")
            if len(parts) == 3 and parts[0] == "encoder" and parts[1] == "stages" and parts[2].isdigit():
                stage_by_index[int(parts[2])] = name
        return [stage_by_index[i] for i in sorted(stage_by_index.keys())]

    def _resolve_target_stage_names(self) -> List[str]:
        stage_names = self._get_encoder_stage_names()
        if len(stage_names) == 0:
            return []
        resolved = []
        total = len(stage_names)
        for idx in self.target_stage_indices:
            mapped_idx = total + idx if idx < 0 else idx
            if 0 <= mapped_idx < total:
                resolved.append(stage_names[mapped_idx])
        dedup = []
        for n in resolved:
            if n not in dedup:
                dedup.append(n)
        return dedup

    @staticmethod
    def _infer_stage_channels(stage_module: nn.Module) -> int | None:
        channels = None
        for m in stage_module.modules():
            if isinstance(m, nn.Conv3d):
                channels = m.out_channels
        return channels

    def _build_fdca_module(self, stage_name: str, channels: int, device: torch.device | None = None) -> nn.Module:
        module = FDCALite3D(
            channels=channels,
            reduction=self.fdca_reduction,
            residual_init=self.fdca_residual_init,
        )
        if device is not None:
            module = module.to(device=device)
        key = self._module_key(stage_name)
        self.stage_fdca[key] = module
        self._stage_name_to_key[stage_name] = key
        return module

    def _get_fdca_module(self, stage_name: str, output: torch.Tensor) -> nn.Module:
        key = self._stage_name_to_key.get(stage_name)
        if key is not None and key in self.stage_fdca:
            return self.stage_fdca[key]
        return self._build_fdca_module(stage_name=stage_name, channels=output.shape[1], device=output.device)

    def _make_stage_hook(self, stage_name: str):
        key = self._stage_name_to_key.get(stage_name)

        def _hook(_module, _inputs, output):
            if not torch.is_tensor(output):
                return output
            if key is not None and key in self.stage_fdca:
                fdca_module = self.stage_fdca[key]
            else:
                fdca_module = self._get_fdca_module(stage_name, output)
            return fdca_module(output)

        return _hook

    def _register_stage_hooks(self) -> None:
        if len(self._hook_handles) > 0:
            return
        modules_by_name = dict(self.backbone.named_modules())
        for stage_name in self._resolve_target_stage_names():
            stage_module = modules_by_name.get(stage_name)
            if stage_module is None:
                continue
            channels = self._infer_stage_channels(stage_module)
            if channels is not None:
                self._build_fdca_module(stage_name=stage_name, channels=channels, device=None)
            handle = stage_module.register_forward_hook(self._make_stage_hook(stage_name))
            self._hook_handles.append(handle)
            self._applied_stage_names.append(stage_name)

    def remove_hooks(self) -> None:
        for h in self._hook_handles:
            h.remove()
        self._hook_handles = []
        self._applied_stage_names = []

    def _forward_backbone(self, x: torch.Tensor) -> Any:
        return super()._forward_backbone(x)
