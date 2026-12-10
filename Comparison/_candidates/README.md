# Model candidates (temporary review set)

Test renders for picking better-suited models than the current
`4x-PurePhoto-RealPLSKR` / `8x-BoyMeBob-Redux` pair, which produces GAN
artifacts (smearing, jagged edges, oversaturation) on the small, compressed
demo inputs. Every file here is the plain upscaled result, downscaled to a
1600 px long edge.

Test inputs:
- `3D_Furry.png` - rendered with **all six** candidates (256x256 source).
- `OC_Dragon.png` - rendered with five candidates (360x805 source; the 8x
  SwinIR is skipped here - a transformer 8x on CPU would take hours, and its
  character is already visible on `3D_Furry`).

| Folder | Arch | Scale | Trained for |
|---|---|---|---|
| `4x-Nomos2/` | RealPLKSR (dySample) | 4x | real photos |
| `4x-pix-span/` | SPAN | 4x | pixel-art style |
| `4x-UltraSharpV2/` | DAT | 4x | general, sharp |
| `4x-PBRify/` | DAT | 4x | PBR game textures |
| `8x-TGHQFace/` | ESRGAN | 8x | faces / portraits |
| `8x-SwinIR/` | SwinIR-M (classicalSR-DF2K) | 8x | classical photos, smooth |

Compare each against `inputs/3D_Furry.jpg` and `inputs/OC_Dragon.jpg`. Once
the winning model(s) are picked, this folder gets deleted and
`Comparison/` is re-rendered with them at full quality.
