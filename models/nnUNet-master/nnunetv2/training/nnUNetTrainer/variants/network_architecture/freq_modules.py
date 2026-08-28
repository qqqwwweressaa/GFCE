import torch
from torch import nn
import torch.nn.functional as F


def _build_laplacian_kernel_3d() -> torch.Tensor:
    kernel = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
            [[0.0, 1.0, 0.0], [1.0, -6.0, 1.0], [0.0, 1.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    return kernel.view(1, 1, 3, 3, 3)


class ALCLite3D(nn.Module):
    """
    Lightweight high-frequency enhancement module inspired by HFF ALC.

    It applies a depthwise 3D convolution initialized with a Laplacian kernel and
    uses a residual formulation to preserve the original signal.
    """

    def __init__(self, channels: int, kernel_type: str = "laplacian"):
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if kernel_type != "laplacian":
            raise ValueError(f"Unsupported kernel_type: {kernel_type}")

        self.channels = channels
        base_kernel = _build_laplacian_kernel_3d()
        target_kernel = base_kernel.repeat(channels, 1, 1, 1, 1)

        self.conv = nn.Conv3d(
            channels,
            channels,
            kernel_size=3,
            stride=1,
            padding=1,
            groups=channels,
            bias=False,
        )
        self.register_buffer("target_kernel", target_kernel, persistent=True)

        with torch.no_grad():
            self.conv.weight.copy_(target_kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv(x)

    def regularization_loss(self) -> torch.Tensor:
        return torch.mean((self.conv.weight - self.target_kernel) ** 2)


class FDCAChannelGate3D(nn.Module):
    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        hidden = max(8, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv3d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_x = x.mean(dim=(2, 3, 4), keepdim=True)
        max_x = x.amax(dim=(2, 3, 4), keepdim=True)
        att = torch.sigmoid(self.mlp(avg_x) + self.mlp(max_x))
        return x * att


class FDCAPositionalGate3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv3d(2, 1, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        max_x = x.amax(dim=1, keepdim=True)
        avg_x = x.mean(dim=1, keepdim=True)
        att = torch.sigmoid(self.conv(torch.cat([max_x, avg_x], dim=1)))
        return x * att


class FDCASliceGate3D(nn.Module):
    """
    Slice-aware gate over depth dimension.

    Implemented with Conv1d on aggregated slice descriptors to avoid fixed-D
    linear layers and keep compatibility with variable patch depth.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(1, 8, kernel_size=3, padding=1, bias=True)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(8, 1, kernel_size=3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # [B, C, D, H, W] -> [B, 1, D]
        desc = x.mean(dim=(1, 3, 4), keepdim=False).unsqueeze(1)
        att = torch.sigmoid(self.conv2(self.act(self.conv1(desc))))
        att = att.unsqueeze(-1).unsqueeze(-1)  # [B, 1, D, 1, 1]
        return x * att


class FDCALite3D(nn.Module):
    """
    Frequency-domain cross-attention lite block.

    Inspired by HFF FDCA: applies channel/positional/slice gates in frequency
    domain and maps back with inverse FFT.
    """

    def __init__(self, channels: int, reduction: int = 16, residual_init: float = 0.1):
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        self.channel_gate = FDCAChannelGate3D(channels=channels, reduction=reduction)
        self.positional_gate = FDCAPositionalGate3D()
        self.slice_gate = FDCASliceGate3D()
        # Residual scaling for stable warm start.
        self.gamma = nn.Parameter(torch.tensor(float(residual_init), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # cuFFT in half precision requires power-of-two lengths on some kernels.
        # Run FDCA in fp32 and cast back to preserve AMP training stability.
        x_dtype = x.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            x_fp32 = x.float()
            freq_domain = torch.fft.fftn(x_fp32, dim=(2, 3, 4), norm="ortho")
            freq_real = freq_domain.real
            freq_imag = freq_domain.imag

            freq_real = self.channel_gate(freq_real)
            freq_imag = self.channel_gate(freq_imag)

            freq_real = self.positional_gate(freq_real)
            freq_imag = self.positional_gate(freq_imag)

            freq_real = self.slice_gate(freq_real)
            freq_imag = self.slice_gate(freq_imag)

            fused = torch.complex(freq_real, freq_imag)
            x_fdca = torch.fft.ifftn(fused, dim=(2, 3, 4), norm="ortho").real
            out = x_fp32 + self.gamma.float() * x_fdca
        return out.to(dtype=x_dtype)


class LocalWindowSelfAttention3D(nn.Module):
    """
    Lightweight local-window self-attention for 3D feature maps.

    The module computes attention within non-overlapping local windows and keeps
    spatial resolution unchanged. It is designed as a minimally invasive block
    for nnU-Net wrappers.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int = 4,
        window_size: tuple[int, int, int] = (4, 4, 4),
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_sdpa: bool = True,
    ):
        super().__init__()
        if channels < 1:
            raise ValueError(f"channels must be >= 1, got {channels}")
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if channels % num_heads != 0:
            raise ValueError(f"channels ({channels}) must be divisible by num_heads ({num_heads})")
        if len(window_size) != 3 or min(window_size) < 1:
            raise ValueError(f"window_size must be a 3-tuple of positive ints, got {window_size}")

        self.channels = channels
        self.num_heads = num_heads
        self.window_size = tuple(int(i) for i in window_size)
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(channels, channels * 3, bias=True)
        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
        self.proj = nn.Linear(channels, channels, bias=True)
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()
        self.attn_drop_p = float(attn_drop)
        self.use_sdpa = bool(use_sdpa and hasattr(F, "scaled_dot_product_attention"))

    def _pad_to_window(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        _, _, d, h, w = x.shape
        wd, wh, ww = self.window_size
        pad_d = (wd - d % wd) % wd
        pad_h = (wh - h % wh) % wh
        pad_w = (ww - w % ww) % ww
        # F.pad order for 3D: (W_left, W_right, H_left, H_right, D_left, D_right)
        x = F.pad(x, (0, pad_w, 0, pad_h, 0, pad_d))
        return x, (pad_d, pad_h, pad_w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        wd, wh, ww = self.window_size

        x_pad, pads = self._pad_to_window(x)
        _, _, dp, hp, wp = x_pad.shape
        dg, hg, wg = dp // wd, hp // wh, wp // ww
        tokens = wd * wh * ww

        windows = (
            x_pad.view(b, c, dg, wd, hg, wh, wg, ww)
            .permute(0, 2, 4, 6, 3, 5, 7, 1)
            .contiguous()
            .view(b * dg * hg * wg, tokens, c)
        )

        qkv = self.qkv(windows)
        qkv = qkv.view(b * dg * hg * wg, tokens, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4).contiguous()
        q, k, v = qkv[0], qkv[1], qkv[2]

        if self.use_sdpa:
            dropout_p = self.attn_drop_p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=False,
                scale=self.scale,
            )
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(attn, dim=-1)
            attn = self.attn_drop(attn)
            out = attn @ v
        out = out.transpose(1, 2).contiguous().view(b * dg * hg * wg, tokens, c)
        out = self.proj(out)
        out = self.proj_drop(out)

        out = (
            out.view(b, dg, hg, wg, wd, wh, ww, c)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .contiguous()
            .view(b, c, dp, hp, wp)
        )

        pad_d, pad_h, pad_w = pads
        out = out[:, :, : dp - pad_d, : hp - pad_h, : wp - pad_w]

        # Residual form for stable integration.
        return x + out


class LocalWindowCrossAttention3D(nn.Module):
    """
    Lightweight local-window cross-attention for 3D feature maps.

    Query comes from decoder features, while key/value come from encoder skip
    features. Spatial shape is aligned to decoder resolution before attention.
    """

    def __init__(
        self,
        query_channels: int,
        kv_channels: int,
        num_heads: int = 4,
        window_size: tuple[int, int, int] = (4, 4, 4),
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        use_sdpa: bool = True,
    ):
        super().__init__()
        if query_channels < 1 or kv_channels < 1:
            raise ValueError(f"channels must be >= 1, got query={query_channels}, kv={kv_channels}")
        if num_heads < 1:
            raise ValueError(f"num_heads must be >= 1, got {num_heads}")
        if query_channels % num_heads != 0:
            raise ValueError(
                f"query_channels ({query_channels}) must be divisible by num_heads ({num_heads})"
            )
        if len(window_size) != 3 or min(window_size) < 1:
            raise ValueError(f"window_size must be a 3-tuple of positive ints, got {window_size}")

        self.query_channels = query_channels
        self.kv_channels = kv_channels
        self.num_heads = num_heads
        self.window_size = tuple(int(i) for i in window_size)
        self.head_dim = query_channels // num_heads
        self.scale = self.head_dim ** -0.5

        self.q = nn.Linear(query_channels, query_channels, bias=True)
        self.kv = nn.Linear(kv_channels, query_channels * 2, bias=True)
        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0 else nn.Identity()
        self.proj = nn.Linear(query_channels, query_channels, bias=True)
        self.proj_drop = nn.Dropout(proj_drop) if proj_drop > 0 else nn.Identity()
        self.attn_drop_p = float(attn_drop)
        self.use_sdpa = bool(use_sdpa and hasattr(F, "scaled_dot_product_attention"))

    def _pad_pair_to_window(self, x_q: torch.Tensor, x_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int]]:
        _, _, d, h, w = x_q.shape
        wd, wh, ww = self.window_size
        pad_d = (wd - d % wd) % wd
        pad_h = (wh - h % wh) % wh
        pad_w = (ww - w % ww) % ww
        # F.pad order for 3D: (W_left, W_right, H_left, H_right, D_left, D_right)
        x_q = F.pad(x_q, (0, pad_w, 0, pad_h, 0, pad_d))
        x_kv = F.pad(x_kv, (0, pad_w, 0, pad_h, 0, pad_d))
        return x_q, x_kv, (pad_d, pad_h, pad_w)

    def _window_partition(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int, int]]:
        b, c, d, h, w = x.shape
        wd, wh, ww = self.window_size
        dg, hg, wg = d // wd, h // wh, w // ww
        tokens = wd * wh * ww
        windows = (
            x.view(b, c, dg, wd, hg, wh, wg, ww)
            .permute(0, 2, 4, 6, 3, 5, 7, 1)
            .contiguous()
            .view(b * dg * hg * wg, tokens, c)
        )
        return windows, (b, dg, hg, wg)

    def _window_unpartition(self, x: torch.Tensor, b: int, dg: int, hg: int, wg: int, dp: int, hp: int, wp: int) -> torch.Tensor:
        wd, wh, ww = self.window_size
        out = (
            x.view(b, dg, hg, wg, wd, wh, ww, self.query_channels)
            .permute(0, 7, 1, 4, 2, 5, 3, 6)
            .contiguous()
            .view(b, self.query_channels, dp, hp, wp)
        )
        return out

    def forward(self, x_q: torch.Tensor, x_kv: torch.Tensor) -> torch.Tensor:
        if x_kv.shape[2:] != x_q.shape[2:]:
            x_kv = F.interpolate(x_kv, size=x_q.shape[2:], mode="trilinear", align_corners=False)

        b, _, d, h, w = x_q.shape
        x_q_pad, x_kv_pad, pads = self._pad_pair_to_window(x_q, x_kv)
        _, _, dp, hp, wp = x_q_pad.shape

        q_windows, meta = self._window_partition(x_q_pad)
        kv_windows, _ = self._window_partition(x_kv_pad)
        b_meta, dg, hg, wg = meta
        tokens = q_windows.shape[1]

        q = self.q(q_windows)
        kv = self.kv(kv_windows)
        q = q.view(b_meta * dg * hg * wg, tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3).contiguous()
        kv = kv.view(b_meta * dg * hg * wg, tokens, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).contiguous()
        k, v = kv[0], kv[1]

        if self.use_sdpa:
            dropout_p = self.attn_drop_p if self.training else 0.0
            out = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=None,
                dropout_p=dropout_p,
                is_causal=False,
                scale=self.scale,
            )
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = torch.softmax(attn, dim=-1)
            attn = self.attn_drop(attn)
            out = attn @ v

        out = out.transpose(1, 2).contiguous().view(b_meta * dg * hg * wg, tokens, self.query_channels)
        out = self.proj(out)
        out = self.proj_drop(out)

        out = self._window_unpartition(out, b_meta, dg, hg, wg, dp, hp, wp)
        pad_d, pad_h, pad_w = pads
        out = out[:, :, : dp - pad_d, : hp - pad_h, : wp - pad_w]

        return x_q + out
