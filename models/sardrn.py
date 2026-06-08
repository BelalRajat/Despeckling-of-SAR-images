# models/sardrn.py
# SAR-DRN + Sub-band Pyramid Attention (SPA) + Efficient Channel Attention (ECA)
# Extracted from ALLABLATION_ECA.py for standalone GUI deployment.
#
# Architecture reference:
#   Base : Zhang et al., Remote Sensing 2018  (SAR-DRN)
#   SPA  : Li et al., arXiv:2012.12481        (Sub-band Pyramid Attention)
#   ECA  : Wang et al., CVPR 2020             (Efficient Channel Attention)

import torch
import torch.nn as nn
import torch.nn.functional as F

# ─────────────────────────────────────────────────────────────────────────────
# Valid SPA/ECA insertion positions
# ─────────────────────────────────────────────────────────────────────────────
VALID_SPA_POSITIONS = frozenset([
    'after_L1',    # skip1 source
    'after_L2',    # pre skip1-add
    'after_L3',    # post skip1
    'after_L4',    # skip2 source
    'after_L5',    # decoder early
    'after_L6',    # pre skip2-add
    'before_L7',   # pre final conv (on 64-ch features)
])

DEFAULT_SPA_CONFIG = {k: False for k in VALID_SPA_POSITIONS}

# Pre-defined ablation configurations
ABLATION_CONFIGS = {
    'baseline': {},
    'skip_only': {
        'after_L1': True,
        'after_L4': True,
    },
    'L1_only':      {'after_L1':  True},
    'L2_only':      {'after_L2':  True},
    'L3_only':      {'after_L3':  True},
    'L4_only':      {'after_L4':  True},
    'L5_only':      {'after_L5':  True},
    'L6_only':      {'after_L6':  True},
    'L7_only':      {'before_L7': True},
    'encoder_only': {
        'after_L1': True, 'after_L2': True,
        'after_L3': True, 'after_L4': True,
    },
    'decoder_only': {
        'after_L5':  True, 'after_L6':  True, 'before_L7': True,
    },
    'L1_L4_L6': {
        'after_L1': True, 'after_L4': True, 'after_L6': True,
    },
    'all': {k: True for k in VALID_SPA_POSITIONS},
}


# ─────────────────────────────────────────────────────────────────────────────
# Haar Wavelet DWT/IDWT
# ─────────────────────────────────────────────────────────────────────────────

def _make_haar_filters():
    ll = torch.tensor([[[[1, 1], [1, 1]]]], dtype=torch.float32) * 0.5
    lh = torch.tensor([[[[1, 1], [-1, -1]]]], dtype=torch.float32) * 0.5
    hl = torch.tensor([[[[1, -1], [1, -1]]]], dtype=torch.float32) * 0.5
    hh = torch.tensor([[[[1, -1], [-1, 1]]]], dtype=torch.float32) * 0.5
    return torch.cat([ll, lh, hl, hh], dim=0)


class _HaarDWT2d(nn.Module):
    """Fixed Haar DWT: (B, C, H, W) → (B, 4C, H/2, W/2)."""
    def __init__(self):
        super().__init__()
        self.register_buffer('f', _make_haar_filters())

    def forward(self, x):
        b, c, h, w = x.shape
        out = F.conv2d(x.reshape(b * c, 1, h, w),
                       self.f.type_as(x), stride=2)
        return out.reshape(b, c * 4, h // 2, w // 2)


class _HaarIDWT2d(nn.Module):
    """Fixed Haar IDWT: (B, 4C, H/2, W/2) → (B, C, H, W)."""
    def __init__(self):
        super().__init__()
        self.register_buffer('f', _make_haar_filters())

    def forward(self, x):
        b, c4, h2, w2 = x.shape
        c = c4 // 4
        out = F.conv_transpose2d(x.reshape(b * c, 4, h2, w2),
                                 self.f.type_as(x), stride=2)
        return out.reshape(b, c, h2 * 2, w2 * 2)


# ─────────────────────────────────────────────────────────────────────────────
# Attention Modules
# ─────────────────────────────────────────────────────────────────────────────

class _SubbandAttn(nn.Module):
    """SE-style channel attention for one DWT subband."""
    def __init__(self, ch, reduction=4):
        super().__init__()
        inter = max(ch // reduction, 8)
        self.att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(ch, inter, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(inter, ch, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.att(x)


class SubbandPyramidAttention(nn.Module):
    """Sub-band Pyramid Attention (SPA) — Li et al. arXiv:2012.12481."""
    def __init__(self, channels: int, reduction: int = 4, levels: int = 1):
        super().__init__()
        self.levels = levels
        self.dwt    = _HaarDWT2d()
        self.idwt   = _HaarIDWT2d()
        self.detail_atts = nn.ModuleList([
            nn.ModuleList([
                _SubbandAttn(channels, reduction),  # LH
                _SubbandAttn(channels, reduction),  # HL
                _SubbandAttn(channels, reduction),  # HH
            ])
            for _ in range(levels)
        ])
        self.ll_att = _SubbandAttn(channels, reduction)
        self.alpha  = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        return x + self.alpha * (self._forward(x, 0) - x)

    def _forward(self, x, lvl):
        C  = x.shape[1]
        xd = self.dwt(x)
        ll, lh, hl, hh = xd[:, :C], xd[:, C:2*C], xd[:, 2*C:3*C], xd[:, 3*C:]
        lh = self.detail_atts[lvl][0](lh)
        hl = self.detail_atts[lvl][1](hl)
        hh = self.detail_atts[lvl][2](hh)
        ll = self._forward(ll, lvl + 1) if lvl + 1 < self.levels else self.ll_att(ll)
        return self.idwt(torch.cat([ll, lh, hl, hh], dim=1))


class ECABlock(nn.Module):
    """Efficient Channel Attention (ECA) — Wang et al. CVPR 2020."""
    def __init__(self, channels: int, k_size: int = 3):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv     = nn.Conv1d(1, 1, kernel_size=k_size,
                                  padding=(k_size - 1) // 2, bias=False)
        self.sigmoid  = nn.Sigmoid()

    def forward(self, x):
        b, c, h, w = x.size()
        y = self.avg_pool(x).view(b, 1, c)
        y = self.conv(y).view(b, c, 1, 1)
        return x * self.sigmoid(y)


class SPA_ECA(nn.Module):
    """Hybrid SPA + ECA block — SPA first, then ECA."""
    def __init__(self, channels: int, reduction: int = 4,
                 levels: int = 1, k_size: int = 3):
        super().__init__()
        self.spa = SubbandPyramidAttention(channels, reduction, levels)
        self.eca = ECABlock(channels, k_size)

    def forward(self, x):
        return self.eca(self.spa(x))


# ─────────────────────────────────────────────────────────────────────────────
# SAR-DRN backbone
# ─────────────────────────────────────────────────────────────────────────────

class DilatedBlock(nn.Module):
    """Dilated conv + ReLU, no BN (Zhang et al. 2018)."""
    def __init__(self, in_ch, out_ch, dilation):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3,
                              padding=dilation, dilation=dilation, bias=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x))


class SARDRN(nn.Module):
    """
    SAR-DRN with configurable Attention insertion (SPA, ECA, or SPA+ECA)
    at all 7 intermediate positions.

    Args:
        in_channels    : 1 for single-pol SAR
        spa_config     : dict mapping position key → bool.
                         Missing keys default to False.
        spa_reduction  : SE bottleneck ratio inside SPA (default 4)
        spa_levels     : DWT pyramid depth (1 or 2, default 1)
        attention_mode : 'spa_eca' (both in series), 'spa' (SPA only),
                         or 'eca' (ECA only)
    """

    def __init__(self, in_channels=1,
                 spa_config=None,
                 spa_reduction=4,
                 spa_levels=1,
                 attention_mode='spa_eca'):
        super().__init__()
        self.attention_mode = attention_mode

        cfg = dict(DEFAULT_SPA_CONFIG)
        if spa_config:
            unknown = set(spa_config) - VALID_SPA_POSITIONS
            if unknown:
                raise ValueError(f'Unknown attention position(s): {unknown}')
            cfg.update(spa_config)
        self.spa_cfg = cfg

        # SAR-DRN layers
        self.L1 = DilatedBlock(in_channels, 64, dilation=1)
        self.L2 = DilatedBlock(64, 64, dilation=2)
        self.L3 = DilatedBlock(64, 64, dilation=3)
        self.L4 = DilatedBlock(64, 64, dilation=4)
        self.L5 = DilatedBlock(64, 64, dilation=3)
        self.L6 = DilatedBlock(64, 64, dilation=2)
        self.L7 = nn.Conv2d(64, in_channels, 3, padding=1, bias=True)

        self._init_weights()

        # Attention modules
        def _attn_or_id(key):
            if cfg[key]:
                if attention_mode == 'spa_eca':
                    return SPA_ECA(64, spa_reduction, spa_levels, 3)
                elif attention_mode == 'eca':
                    return ECABlock(64, 3)
                else:  # 'spa'
                    return SubbandPyramidAttention(64, spa_reduction, spa_levels)
            return nn.Identity()

        self.spa_after_L1  = _attn_or_id('after_L1')
        self.spa_after_L2  = _attn_or_id('after_L2')
        self.spa_after_L3  = _attn_or_id('after_L3')
        self.spa_after_L4  = _attn_or_id('after_L4')
        self.spa_after_L5  = _attn_or_id('after_L5')
        self.spa_after_L6  = _attn_or_id('after_L6')
        self.spa_before_L7 = _attn_or_id('before_L7')

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, a=0, mode='fan_in')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def active_positions(self):
        return sorted(k for k, v in self.spa_cfg.items() if v)

    def forward(self, x):
        f1 = self.spa_after_L1(self.L1(x))
        f2 = self.spa_after_L2(self.L2(f1))
        f3 = self.spa_after_L3(self.L3(f2 + f1))
        f4 = self.spa_after_L4(self.L4(f3))
        f5 = self.spa_after_L5(self.L5(f4))
        f6 = self.spa_after_L6(self.L6(f5))
        f6 = self.spa_before_L7(f6 + f4)
        phi = self.L7(f6)          # predicted speckle residual
        return phi                 # denoised = x - phi


def _strip_thop_keys(state_dict: dict) -> dict:
    """
    Remove 'total_ops' and 'total_params' buffers injected by thop.profile()
    during FLOPs estimation at training time.  These are not real model weights
    and must be stripped before load_state_dict().
    """
    return {
        k: v for k, v in state_dict.items()
        if not k.endswith('total_ops') and not k.endswith('total_params')
    }


def _extract_state_dict(ckpt: dict):
    """
    Robustly extract the model state dict from a checkpoint that may use
    any of several common key conventions, or may itself be a raw state dict.
    """
    for key in ('model_state_dict', 'model', 'state_dict', 'net'):
        if key in ckpt:
            return ckpt[key]
    # If none of the above, check whether the checkpoint IS the state dict
    # (all values are tensors and none are nested dicts with 'epoch' etc.)
    if all(hasattr(v, 'shape') for v in ckpt.values()):
        return ckpt
    raise KeyError(
        f"Cannot find model state dict in checkpoint.  "
        f"Available top-level keys: {list(ckpt.keys())}"
    )


def load_model(ckpt_path, device='cpu'):
    """
    Load a SARDRN model from a checkpoint file (.pth).

    Handles:
    * Checkpoints saved by the training script (has 'model_state_dict' key)
    * Checkpoints saved with alternative key names ('model', 'state_dict')
    * Raw state dicts (the .pth is the OrderedDict itself)
    * thop profiling keys (total_ops / total_params) — stripped automatically

    Falls back to 'skip_only' SPA config if no model_config is stored.
    """
    import torch
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # If the checkpoint itself is a plain OrderedDict (raw state dict), wrap it
    if not isinstance(ckpt, dict) or all(hasattr(v, 'shape') for v in ckpt.values()):
        raw_sd = ckpt
        saved  = {}
        meta   = {}
    else:
        raw_sd = _extract_state_dict(ckpt)
        saved  = ckpt.get('model_config', {})
        meta   = ckpt

    # Strip thop profiling buffers
    clean_sd = _strip_thop_keys(raw_sd)

    fallback_cfg = ABLATION_CONFIGS['skip_only']
    model = SARDRN(
        in_channels    = saved.get('in_channels',    1),
        spa_config     = saved.get('spa_config',     fallback_cfg),
        spa_reduction  = saved.get('spa_reduction',  4),
        spa_levels     = saved.get('spa_levels',     1),
        attention_mode = saved.get('attention_mode', 'spa_eca'),
    )

    missing, unexpected = model.load_state_dict(clean_sd, strict=False)
    if missing:
        print(f"  ⚠  Missing keys  ({len(missing)}): {missing[:5]}{'…' if len(missing)>5 else ''}")
    if unexpected:
        print(f"  ⚠  Unexpected keys ({len(unexpected)}) — ignored (likely thop artefacts)")

    model.to(device)
    model.eval()
    print(f"✓ Loaded: {ckpt_path}  |  "
          f"epoch={meta.get('epoch','?')}  "
          f"best_psnr={meta.get('best_psnr', 0):.2f} dB")
    print(f"  Active positions: {model.active_positions() or ['none (baseline)']}")
    return model
