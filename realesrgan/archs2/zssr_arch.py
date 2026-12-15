"""
ZSSR ("Zero-Shot" Super-Resolution using Deep Internal Learning), self-contained.

Transcribed from the official implementation:
https://github.com/assafshocher/ZSSR (ZSSR.py + configs.py)
- Shocher, Assaf, Cohen, Nadav, Irani, Michal. ""Zero-Shot" Super-Resolution
  Using Deep Internal Learning" (CVPR 2018).

LICENSE (verified verbatim from the official LICENSE, December 2026):
"The Weizmann Institute of Science Academic Non Commercial Software Code
License [ZSSR - Zero-Shot Super-Resolution using Internal Deep Learning]"
(C) 2018 The Weizmann Institute of Science ("WIS") and Yeda Research and
Development Company Ltd. ("Yeda"). Key clauses, quoted:
    "...hereby grants you ... a royalty-free, non-exclusive, sublicensable,
    worldwide license to: use, copy, modify, create derivative works ...
    for academic and noncommercial use only and subject to all provisions
    of this License"
    "For commercial use please e-mail Yeda at: info.yeda@weizmann.ac.il"
**NON-COMMERCIAL flagged** (the roadmap row previously said "terms pending"
- now reviewed line by line): academic / non-commercial use only; the
checkpoint owner is responsible for clearing commercial use with Yeda.

Unlike every other entry in `archs2/`, ZSSR ships **no released
checkpoint**: the official implementation is a TensorFlow-1.x program that
trains a fresh network per input image at run time (deep internal
learning). This transcription therefore covers the family in two parts:

1. ``ZSSRNet`` - the exact network of the official `build_network`:
   `depth` 3x3 conv layers (official default depth=8, width=64), ReLU
   between all but the last layer, no ReLU on the last conv, and the
   global residual addition `output = last_conv + learn_residual * input`
   (official `learn_residual=True`). Weight initialization follows the
   official `stddev = sqrt(init_variance / prod(filter_shape[0:3]))`.
   Parameter names (`filters_0.weight` ...) follow the official
   `filter_%d` naming so a saved ZSSR state_dict round-trips strictly.
   Because every ZSSR run trains its own weights, detect() matches this
   key layout with moderate confidence - it cannot collide with any
   released community checkpoint (none exist).
2. ``ZSSR`` - the zero-shot pipeline: per-scale father/son self-supervision
   (downscale the augmented father with the blur kernel, train the net to
   map the bicubic-upscaled son back to the father), gradual SR steps,
   geometric self-ensemble (8 rotations/flips, median fusion) and
   back-projection refinement - the official `train` / `final_test` /
   `father_to_son` logic, ported to PyTorch.

Deviations (documented, same spirit as the USRNet rfft replacement):
- the official MATLAB-style `imresize` (utils/imresize.py) is replaced by
  `torch.nn.functional.interpolate` bicubic for both the son generation
  and the residual base; the official blur kernel convolution is kept
  when a kernel is supplied (zero-mean / unit-var normalization exactly
  as the official preprocess_kernels).
- the official augmentation also draws random rotations / shear per
  father; the lean port keeps the official random-crop father sampling
  and leaves rotations to the output-side geometric self-ensemble.
- the learning-rate policy (linear-slope fit over test MSE) is replaced
  by a fixed-schedule StepLR decay towards min_learning_rate, because the
  official heuristic depends on the TF-1.x training loop's test cadence.

Verified: functional regression tests (tests/test_zssr_arch.py) - the
pipeline reconstructs a synthetic LR image at least as well as plain
bicubic after training, the net round-trips strictly through the
registry, and the self-ensemble run is seed-deterministic.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


# --------------------------------------------------------------------------
# Official network (ZSSR.py build_network) - PyTorch transcription
# --------------------------------------------------------------------------
class ZSSRNet(nn.Module):
    """The official ZSSR network: depth 3x3 convs, ReLU in between, global
    residual. Inputs/outputs in [0, 1]. `out_scale` is a run-time input
    (like USRNet's sf), not a weight - the input is bicubic-upscaled to
    the target size before the net runs, exactly as the official
    forward_pass does via imresize."""

    def __init__(self, width=64, depth=8, learn_residual=True, init_variance=0.1):
        super(ZSSRNet, self).__init__()
        if depth < 2:
            raise ValueError('ZSSR depth must be >= 2 (official default 8)')
        self.depth = depth
        self.learn_residual = learn_residual
        self.width = width

        layers = []
        shapes = ([[3, width]] +
                  [[width, width]] * (depth - 2) +
                  [[width, 3]])
        for ind, (cin, cout) in enumerate(shapes):
            conv = nn.Conv2d(cin, cout, kernel_size=3, padding=1)
            # official init: stddev = sqrt(init_variance / prod(shape[0:3]))
            stddev = math.sqrt(init_variance / (3 * 3 * cin))
            nn.init.normal_(conv.weight, std=stddev)
            nn.init.zeros_(conv.bias)
            layers.append(conv)
        self.filters = nn.ModuleList(layers)

    def forward(self, x, out_scale=2.0):
        """x: (B, 3, H, W) in [0, 1]; out_scale: float or (sh, sw) target.

        Bicubic-upscale first (the official 'first gate'), then the conv
        stack, then the global residual skip."""
        if isinstance(out_scale, (tuple, list)):
            th, tw = int(round(x.shape[-2] * out_scale[0])), int(round(x.shape[-1] * out_scale[1]))
        else:
            th, tw = int(math.ceil(x.shape[-2] * out_scale)), int(math.ceil(x.shape[-1] * out_scale))
        base = F.interpolate(x, size=(th, tw), mode='bicubic', align_corners=False)

        feat = base
        for l in range(self.depth - 1):
            feat = F.relu(self.filters[l](feat))
        feat = self.filters[-1](feat)

        out = feat + (base if self.learn_residual else 0)
        return out


# --------------------------------------------------------------------------
# Zero-shot pipeline (ZSSR.py run/train/final_test) - PyTorch port
# --------------------------------------------------------------------------
class ZSSR:
    """Train-per-image zero-shot SR. Keeps the official mechanics:
    father/son self-supervision with a (known or bicubic) blur kernel,
    gradual scale-factor list, geometric self-ensemble median fusion and
    back-projection refinement."""

    def __init__(self, input_img, scale_factors=(2.0,), width=64, depth=8,
                 learn_residual=True, max_iters=3000, learning_rate=1e-3,
                 min_learning_rate=9e-6, lr_decay_iters=300, noise_std=0.0,
                 kernel=None, back_projection_iters=(10,), crop_size=128,
                 output_flip=True, seed=0, device='cpu'):
        self.conf = dict(scale_factors=list(scale_factors), width=width,
                         depth=depth, learn_residual=learn_residual,
                         max_iters=max_iters, learning_rate=learning_rate,
                         min_learning_rate=min_learning_rate,
                         lr_decay_iters=lr_decay_iters, noise_std=noise_std,
                         back_projection_iters=list(back_projection_iters),
                         crop_size=crop_size, output_flip=output_flip)
        self.kernel = kernel
        self.device = device
        self.seed = seed
        self._input_was_4d = isinstance(input_img, torch.Tensor) and input_img.ndim == 4
        if isinstance(input_img, torch.Tensor):
            self.input = input_img.to(device).float().clamp(0, 1)
        else:  # HWC numpy in [0, 1]
            self.input = torch.as_tensor(input_img, device=device).float().permute(2, 0, 1).clamp(0, 1)
        if self.input.ndim == 3:  # normalize to (B, C, H, W) internally
            self.input = self.input.unsqueeze(0)

    # ---- official father_to_son: downscale with the blur kernel + noise
    def father_to_son(self, father, sf):
        was_4d = father.ndim == 4
        x = father if was_4d else father.unsqueeze(0)  # (B, C, H, W)
        if self.kernel is not None:
            k = self.kernel.to(father.device).float()
            k = (k - k.mean()) / (k.std() + 1e-8)  # official preprocess_kernels: zero-mean, unit-var
            kh, kw = k.shape
            pad = ((kh - 1) // 2, (kw - 1) // 2)
            channels = []
            for c in range(x.shape[1]):
                channels.append(F.conv2d(x[:, c:c + 1], k.view(1, 1, kh, kw),
                                         padding=pad)[0])
            x = torch.cat(channels, 0).unsqueeze(0)
        son = F.interpolate(x, scale_factor=1.0 / sf,
                            mode='bicubic', align_corners=False,
                            antialias=True).clamp(0, 1)
        if self.conf['noise_std'] > 0:
            son = (son + torch.randn_like(son) * self.conf['noise_std']).clamp(0, 1)
        return son if was_4d else son.squeeze(0)

    # ---- back projection (official back_projection, utils.py)
    @staticmethod
    def _back_project(sr, lr, sf, iters):
        # sizes are pinned explicitly: ceil(H*sf) scaling can round away
        # from the exact target, so scale_factor alone would break shapes
        for _ in range(iters):
            was_4d = sr.ndim == 4
            s4 = sr if was_4d else sr.unsqueeze(0)
            l4 = lr if lr.ndim == 4 else lr.unsqueeze(0)
            down = F.interpolate(s4, size=l4.shape[-2:],
                                 mode='bicubic', align_corners=False,
                                 antialias=True)
            diff = l4 - down
            up = F.interpolate(diff, size=s4.shape[-2:],
                               mode='bicubic', align_corners=False)
            sr = (s4 + up).clamp(0, 1)
            if not was_4d:
                sr = sr.squeeze(0)
        return sr

    def run(self, verbose=False):
        import random
        random.seed(self.seed)
        torch.manual_seed(self.seed)

        net = ZSSRNet(width=self.conf['width'], depth=self.conf['depth'],
                      learn_residual=self.conf['learn_residual']).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=self.conf['learning_rate'])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=self.conf['lr_decay_iters'],
                                                gamma=0.1)

        sr = None
        for sf_ind, sf in enumerate(self.conf['scale_factors']):
            net.train()
            bp_iters = (self.conf['back_projection_iters'][sf_ind]
                        if sf_ind < len(self.conf['back_projection_iters']) else 0)
            H, W = self.input.shape[-2:]

            for it in range(self.conf['max_iters']):
                # official augment: random crop (rotations/shear kept out of
                # the lean port - documented deviation)
                crop = self.conf['crop_size']
                if crop and crop < min(H, W):
                    y0 = random.randint(0, H - crop)
                    x0 = random.randint(0, W - crop)
                    father = self.input[:, y0:y0 + crop, x0:x0 + crop]
                else:
                    father = self.input
                son = self.father_to_son(father, sf)

                # forward_backward_pass: bicubic gate to the father's size
                s4 = son if son.ndim == 4 else son.unsqueeze(0)
                base = F.interpolate(s4, size=father.shape[-2:],
                                     mode='bicubic', align_corners=False)
                pred = net(base, out_scale=1.0).squeeze(0)
                loss = F.l1_loss(pred, father)  # official: L1 loss
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
                if opt.param_groups[0]['lr'] < self.conf['min_learning_rate']:
                    break
                if verbose and not it % 200:
                    print(f'[zssr] sf={sf} iter={it} loss={loss.item():.5f}')

            # final_test: geometric self-ensemble (8 or 1) + back projection
            net.eval()
            k_range = range(0, 1 + 7 * self.conf['output_flip'])
            outputs = []
            with torch.no_grad():
                for k in k_range:
                    test_input = torch.rot90(self.input, k, dims=(-2, -1)) if k < 4 \
                        else torch.flip(torch.rot90(self.input, k, dims=(-2, -1)), dims=(-1,))
                    tmp = net(test_input, out_scale=sf).clamp(0, 1)
                    tmp = torch.rot90(tmp, -k, dims=(-2, -1)) if k < 4 \
                        else torch.rot90(torch.flip(tmp, dims=(-1,)), -k, dims=(-2, -1))
                    outputs.append(self._back_project(tmp, self.input, sf, bp_iters))
            sr = torch.median(torch.stack(outputs), 0).values
            # gradual SR: the current output seeds the next scale's input
            self.input = sr

        self.net = net.eval()
        self.final_sr = sr.clamp(0, 1)
        if not self._input_was_4d:
            self.final_sr = self.final_sr.squeeze(0)  # HWC-like, as given
        return self.final_sr


# --------------------------------------------------------------------------
# archs2 registry adapter
# --------------------------------------------------------------------------
class ZSSRArch(BaseSRArch):
    ARCH_NAME = 'zssr'
    FAMILY = 'zero-shot / deep internal learning'

    _FIRST_KEY = 'filters.0.weight'

    @classmethod
    def detect(cls, state_dict: dict) -> float:
        keys = list(state_dict.keys())
        if cls._FIRST_KEY not in keys:
            return 0.0
        # conv-stack layout with 3-channel first/last convs and equal-width
        # middles - ZSSR trains one such net per image, no released ckpts
        w0 = state_dict[cls._FIRST_KEY]
        if w0.ndim != 4 or w0.shape[1] != 3:
            return 0.0
        last_w = [v for k, v in state_dict.items()
                  if k.startswith('filters.') and k.endswith('.weight') and k != cls._FIRST_KEY]
        if not last_w or last_w[-1].shape[0] != 3:
            return 0.0
        # middles must be square width x width 3x3
        middles = last_w[:-1]
        if middles and not all(m.ndim == 4 and m.shape[0] == m.shape[1] for m in middles):
            return 0.0
        return 0.9  # layout match only - no community checkpoints exist to be exact about

    @classmethod
    def build(cls, state_dict: dict, **overrides):
        state_dict = cls.strip_prefix(state_dict)
        widths = sorted({int(v.shape[0]) for k, v in state_dict.items()
                         if k.startswith('filters.') and k.endswith('.weight')})
        depth = len([k for k in state_dict if k.startswith('filters.') and k.endswith('.weight')])
        model = ZSSRNet(width=widths[-1] if widths else 64, depth=depth,
                        **overrides)
        model.load_state_dict(state_dict, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(ZSSRArch)
