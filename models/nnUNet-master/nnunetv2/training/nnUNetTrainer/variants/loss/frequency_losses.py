import torch
from torch import nn


class FocalFrequencyLoss3D(nn.Module):
    """
    Lightweight 3D focal frequency loss.

    This follows the general idea of HFF focal frequency consistency while
    keeping the implementation minimal and robust for nnU-Net integration.
    """

    def __init__(
        self,
        loss_weight: float = 1.0,
        alpha: float = 1.0,
        ave_spectrum: bool = False,
        log_matrix: bool = False,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.alpha = alpha
        self.ave_spectrum = ave_spectrum
        self.log_matrix = log_matrix
        self.eps = eps

    def _to_frequency(self, x: torch.Tensor) -> torch.Tensor:
        # cuFFT in half precision only supports power-of-two signal sizes.
        # nnU-Net patch sizes here are not guaranteed to satisfy that, so we
        # always compute the FFT branch in fp32 for stability.
        x = x.float()
        freq = torch.fft.fftn(x, dim=(2, 3, 4), norm="ortho")
        return torch.stack((freq.real, freq.imag), dim=-1)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_freq = self._to_frequency(pred)
        target_freq = self._to_frequency(target)

        if self.ave_spectrum:
            pred_freq = pred_freq.mean(dim=0, keepdim=True)
            target_freq = target_freq.mean(dim=0, keepdim=True)

        diff = pred_freq - target_freq
        freq_distance = diff[..., 0].pow(2) + diff[..., 1].pow(2)

        weight_matrix = torch.sqrt(freq_distance + self.eps).pow(self.alpha)
        if self.log_matrix:
            weight_matrix = torch.log1p(weight_matrix)

        max_val = weight_matrix.amax(dim=(2, 3, 4), keepdim=True).clamp_min(self.eps)
        weight_matrix = (weight_matrix / max_val).detach()
        weight_matrix = torch.clamp(weight_matrix, min=0.0, max=1.0)

        loss = (weight_matrix * freq_distance).mean()
        return loss * self.loss_weight
