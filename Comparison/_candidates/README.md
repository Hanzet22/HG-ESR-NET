# Model candidates (temporary review set)

Test renders for picking better-suited models than the current
`4x-PurePhoto-RealPLSKR` / `8x-BoyMeBob-Redux` pair, which produces GAN
artifacts (smearing, jagged edges, oversaturation) on the small, compressed
demo inputs. Every file here is the plain upscaled result, downscaled to a
1600 px long edge.

Test inputs - every candidate is rendered against **all seven** demo inputs
from `inputs/` (3D_Furry, OC_Dragon, FurMony_Character_List,
Gintan_Standing_In_The_Middle_Of_The_City, Hall_TKJ, Human_In_Photo_Effect,
Human_In_Photo_Effect_BW), one PNG per input named after it.

| Folder | Arch | Scale | Trained for |
|---|---|---|---|
| `4x-Nomos2/` | RealPLKSR (dySample) | 4x | real photos |
| `4x-pix-span/` | SPAN | 4x | pixel-art style |
| `4x-UltraSharpV2/` | DAT | 4x | general, sharp |
| `4x-PBRify/` | DAT | 4x | PBR game textures |
| `8x-TGHQFace/` | ESRGAN | 8x | faces / portraits |
| `8x-SwinIR/` | SwinIR-M (classicalSR-DF2K) | 8x | classical photos, smooth |

Compare each against its source in `inputs/`. Once the winning model(s) are
picked, this folder gets deleted and `Comparison/` is re-rendered with them
at full quality.
