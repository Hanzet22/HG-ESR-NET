"""
PromptIR (Prompting for All-in-One Blind Image Restoration), self-contained.

Transcribed from the official implementation:
https://github.com/va1shn9v/PromptIR (net/model.py)
- Potlapalli, Vaishnav, Zamir, Syed Waqas, Khan, Salman, Khan, Fahad
  Shahbaz. "PromptIR: Prompting for All-in-One Blind Image Restoration."
  NeurIPS 2023.

NON-COMMERCIAL LICENSE - the official LICENSE.md is an ACADEMIC PUBLIC
LICENSE, quoted exactly:
    ## ACADEMIC PUBLIC LICENSE
    ### Permissions
    :heavy_check_mark: Non-Commercial use
    :heavy_check_mark: Modification
    :heavy_check_mark: Distribution
    :heavy_check_mark: Private use
    ### Limitations
    :x: Commercial Use
    :x: Liability
    :x: Warranty
    PromptIR is free for use in noncommercial settings: at academic
    institutions for teaching and research use, and at non-profit research
    organizations. [...] If you would like to use PromptIR in commercial
    settings, contact us so we can discuss options.
    (contact per the LICENSE.md: vaishnav.potlapalli@mbzuai.ac.ae)
Treat this entry exactly like the MWCNN / SRFlow / ClassSR entries:
implemented on the owner's explicit call with a clear flag; commercial use
is the checkpoint owner's responsibility.

Module / parameter names are kept identical to the official code
(PromptIR -> patch_embed / encoder_level{1,2,3} / latent / down{1_2,2_3,3_4}
/ up{4_3,3_2,2_1} / decoder_level{1,2,3} / noise_level{1,2,3} /
reduce_{noise_level{1,2,3},noise_channel{1,2,3},chan_level{2,3}} /
prompt{1,2,3} / refinement / output) so the released checkpoints
(promptir_*.pth) load with strict key matching.

Official semantics kept:
- all-in-one restoration (deblur / denoise / denoise-x3): one network, the
  input-conditioned PromptGenBlock prompts route the decoder - no manual
  degradation embedding needed at inference, so it is a plain image -> image
  arch ([0, 1] in / [0, 1] out, scale = 1 like FBCNN).
- the official model.py uses einops only for 4 trivial rearrange calls; the
  transcription replaces them with the exact reshape/permute equivalents
  (b c h w -> b (h w) c etc.), keeping the module torch-only. The unused
  `Rearrange` import of the official file is not carried over.
- decoder=False variant (same weights as decoder=True; the prompt modules
  simply do not exist in that build) is supported.
- forward is residual: output conv + input image, exactly as official.

Verification: bitwise-identical outputs to the official code on CPU
(official instantiation vs registry build, fixed seed).
"""

import numbers

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import BaseSRArch
from .registry import ARCH2_REGISTRY


def to_3d(x):
    # rearrange(x, 'b c h w -> b (h w) c')
    return x.flatten(2).transpose(1, 2)


def to_4d(x, h, w):
    # rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
    return x.transpose(1, 2).reshape(x.shape[0], -1, h, w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim * ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features * 2, hidden_features * 2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features * 2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x


##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        # rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        q = q.reshape(b, self.num_heads, c // self.num_heads, h * w)
        k = k.reshape(b, self.num_heads, c // self.num_heads, h * w)
        v = v.reshape(b, self.num_heads, c // self.num_heads, h * w)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        # rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)
        out = out.reshape(b, c, h, w)

        out = self.project_out(out)
        return out


class resblock(nn.Module):
    def __init__(self, dim):
        super(resblock, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PReLU(),
                                  nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False))

    def forward(self, x):
        res = self.body((x))
        res += x
        return res


##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat // 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat * 2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


##########################################################################
## Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x


##########################################################################
##---------- Prompt Gen Module -----------------------
class PromptGenBlock(nn.Module):
    def __init__(self, prompt_dim=128, prompt_len=5, prompt_size=96, lin_dim=192):
        super(PromptGenBlock, self).__init__()
        self.prompt_param = nn.Parameter(torch.rand(1, prompt_len, prompt_dim, prompt_size, prompt_size))
        self.linear_layer = nn.Linear(lin_dim, prompt_len)
        self.conv3x3 = nn.Conv2d(prompt_dim, prompt_dim, kernel_size=3, stride=1, padding=1, bias=False)

    def forward(self, x):
        B, C, H, W = x.shape
        emb = x.mean(dim=(-2, -1))
        prompt_weights = F.softmax(self.linear_layer(emb), dim=1)
        prompt = prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) \
            * self.prompt_param.unsqueeze(0).repeat(B, 1, 1, 1, 1, 1).squeeze(1)
        prompt = torch.sum(prompt, dim=1)
        prompt = F.interpolate(prompt, (H, W), mode="bilinear")
        prompt = self.conv3x3(prompt)

        return prompt


##########################################################################
##---------- PromptIR -----------------------

class PromptIR(nn.Module):
    def __init__(self,
                 inp_channels=3,
                 out_channels=3,
                 dim=48,
                 num_blocks=[4, 6, 6, 8],
                 num_refinement_blocks=4,
                 heads=[1, 2, 4, 8],
                 ffn_expansion_factor=2.66,
                 bias=False,
                 LayerNorm_type='WithBias',   ## Other option 'BiasFree'
                 decoder=False,
                 ):

        super(PromptIR, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)

        self.decoder = decoder

        if self.decoder:
            self.prompt1 = PromptGenBlock(prompt_dim=64, prompt_len=5, prompt_size=64, lin_dim=96)
            self.prompt2 = PromptGenBlock(prompt_dim=128, prompt_len=5, prompt_size=32, lin_dim=192)
            self.prompt3 = PromptGenBlock(prompt_dim=320, prompt_len=5, prompt_size=16, lin_dim=384)

        self.chnl_reduce1 = nn.Conv2d(64, 64, kernel_size=1, bias=bias)
        self.chnl_reduce2 = nn.Conv2d(128, 128, kernel_size=1, bias=bias)
        self.chnl_reduce3 = nn.Conv2d(320, 256, kernel_size=1, bias=bias)

        self.reduce_noise_channel_1 = nn.Conv2d(dim + 64, dim, kernel_size=1, bias=bias)
        self.encoder_level1 = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads[0],
                                                               ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                               LayerNorm_type=LayerNorm_type)
                                              for i in range(num_blocks[0])])

        self.down1_2 = Downsample(dim)  ## From Level 1 to Level 2

        self.reduce_noise_channel_2 = nn.Conv2d(int(dim * 2 ** 1) + 128, int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.encoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1],
                                                               ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                               LayerNorm_type=LayerNorm_type)
                                              for i in range(num_blocks[1])])

        self.down2_3 = Downsample(int(dim * 2 ** 1))  ## From Level 2 to Level 3

        self.reduce_noise_channel_3 = nn.Conv2d(int(dim * 2 ** 2) + 256, int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.encoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2],
                                                               ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                               LayerNorm_type=LayerNorm_type)
                                              for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim * 2 ** 2))  ## From Level 3 to Level 4
        self.latent = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 3), num_heads=heads[3],
                                                       ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                       LayerNorm_type=LayerNorm_type)
                                      for i in range(num_blocks[3])])

        self.up4_3 = Upsample(int(dim * 2 ** 2))  ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim * 2 ** 1) + 192, int(dim * 2 ** 2), kernel_size=1, bias=bias)
        self.noise_level3 = TransformerBlock(dim=int(dim * 2 ** 2) + 512, num_heads=heads[2],
                                             ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                             LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level3 = nn.Conv2d(int(dim * 2 ** 2) + 512, int(dim * 2 ** 2), kernel_size=1, bias=bias)

        self.decoder_level3 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 2), num_heads=heads[2],
                                                               ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                               LayerNorm_type=LayerNorm_type)
                                              for i in range(num_blocks[2])])

        self.up3_2 = Upsample(int(dim * 2 ** 2))  ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim * 2 ** 2), int(dim * 2 ** 1), kernel_size=1, bias=bias)
        self.noise_level2 = TransformerBlock(dim=int(dim * 2 ** 1) + 224, num_heads=heads[2],
                                             ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                             LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level2 = nn.Conv2d(int(dim * 2 ** 1) + 224, int(dim * 2 ** 2), kernel_size=1, bias=bias)

        self.decoder_level2 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[1],
                                                               ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                               LayerNorm_type=LayerNorm_type)
                                              for i in range(num_blocks[1])])

        self.up2_1 = Upsample(int(dim * 2 ** 1))  ## From Level 2 to Level 1

        self.noise_level1 = TransformerBlock(dim=int(dim * 2 ** 1) + 64, num_heads=heads[2],
                                             ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                             LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level1 = nn.Conv2d(int(dim * 2 ** 1) + 64, int(dim * 2 ** 1), kernel_size=1, bias=bias)

        self.decoder_level1 = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0],
                                                               ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                               LayerNorm_type=LayerNorm_type)
                                              for i in range(num_blocks[0])])

        self.refinement = nn.Sequential(*[TransformerBlock(dim=int(dim * 2 ** 1), num_heads=heads[0],
                                                           ffn_expansion_factor=ffn_expansion_factor, bias=bias,
                                                           LayerNorm_type=LayerNorm_type)
                                          for i in range(num_refinement_blocks)])

        self.output = nn.Conv2d(int(dim * 2 ** 1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        self.scale = 1  # all-in-one restoration at native resolution

    def forward_official(self, inp_img, noise_emb=None):
        """The untouched official forward."""
        inp_enc_level1 = self.patch_embed(inp_img)

        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)

        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)

        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)
        if self.decoder:
            dec3_param = self.prompt3(latent)

            latent = torch.cat([latent, dec3_param], 1)
            latent = self.noise_level3(latent)
            latent = self.reduce_noise_level3(latent)

        inp_dec_level3 = self.up4_3(latent)

        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)

        out_dec_level3 = self.decoder_level3(inp_dec_level3)
        if self.decoder:
            dec2_param = self.prompt2(out_dec_level3)
            out_dec_level3 = torch.cat([out_dec_level3, dec2_param], 1)
            out_dec_level3 = self.noise_level2(out_dec_level3)
            out_dec_level3 = self.reduce_noise_level2(out_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        if self.decoder:

            dec1_param = self.prompt1(out_dec_level2)
            out_dec_level2 = torch.cat([out_dec_level2, dec1_param], 1)
            out_dec_level2 = self.noise_level1(out_dec_level2)
            out_dec_level2 = self.reduce_noise_level1(out_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)

        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.refinement(out_dec_level1)

        out_dec_level1 = self.output(out_dec_level1) + inp_img

        return out_dec_level1

    def forward(self, x, noise_emb=None):
        """Pipeline forward (archs2 convention): [0, 1] in / [0, 1] out."""
        y = self.forward_official(x, noise_emb=noise_emb)
        return y.clamp(0., 1.)


class PromptIRArch(BaseSRArch):
    ARCH_NAME = 'promptir'
    FAMILY = 'all-in-one prompt restoration - NON-COMMERCIAL'

    @classmethod
    def detect(cls, state_dict):
        keys = set(state_dict.keys())
        required = (
            'patch_embed.proj.weight',
            'encoder_level1.0.attn.qkv.weight',
            'latent.0.attn.qkv.weight',
            'decoder_level1.0.attn.qkv.weight',
            'refinement.0.attn.qkv.weight',
            'output.weight',
            'down1_2.body.0.weight',
            'up4_3.body.0.weight',
        )
        if not all(req in keys for req in required):
            return 0.0
        if state_dict['patch_embed.proj.weight'].dim() != 4 \
                or state_dict['patch_embed.proj.weight'].shape[2] != 3:
            return 0.0
        # residual restoration arch: the output conv emits 3 channels
        if state_dict['output.weight'].shape[0] != 3:
            return 0.0
        return 1.0

    @classmethod
    def build(cls, state_dict, **overrides):
        sd = state_dict

        dim = sd['patch_embed.proj.weight'].shape[0]

        def count_level(prefix):
            pos = len(prefix.rstrip('.').split('.'))
            return len({int(k.split('.')[pos]) for k in sd.keys()
                        if k.startswith(prefix) and k.split('.')[pos].isdigit()})

        # Sequential indices run 0..N-1, so the distinct count IS the
        # block count (unlike archs whose trunk has a trailing conv)
        num_blocks = [count_level('encoder_level1.'),
                      count_level('encoder_level2.'),
                      count_level('encoder_level3.'),
                      count_level('latent.')]
        num_refinement_blocks = count_level('refinement.')
        decoder = any(k.startswith('prompt1.') for k in sd.keys())
        # heads are not recoverable from a state_dict (temperature is the
        # only head-shaped tensor but it is trained) - official defaults
        heads = overrides.pop('heads', [1, 2, 4, 8])

        cfg = dict(inp_channels=sd['patch_embed.proj.weight'].shape[1],
                   out_channels=sd['output.weight'].shape[0],
                   dim=dim, num_blocks=num_blocks,
                   num_refinement_blocks=num_refinement_blocks,
                   heads=heads, decoder=decoder)
        cfg.update(overrides)

        model = PromptIR(**cfg)
        model.load_state_dict(sd, strict=True)
        model.eval()
        return model


ARCH2_REGISTRY.register(PromptIRArch)
