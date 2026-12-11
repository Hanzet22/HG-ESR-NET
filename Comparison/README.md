# Comparison / demo results

Upscaled results ("after" images) for the demo inputs in `inputs/`, one PNG
per input named after it, downscaled to a 1600 px long edge. To compare,
open the matching file from `inputs/` next to it.

Rendered with the universal loader, `-s 4 --fp32`, on CPU:

| Folder | Arch | Scale | Tile used |
|---|---|---|---|
| `4x-Nomos2/` | RealPLKSR (dySample) | 4x | 256 |
| `4x-pix-span/` | SPAN | 4x | 512 |
| `4x-UltraSharpV2/` | DAT | 4x | 256 |
| `4x-PBRify/` | DAT | 4x | 256 |
| `8x-TGHQFace/` | ESRGAN | 8x | 64-128 |
| `8x-SwinIR/` | SwinIR-M (classicalSR-DF2K) | 8x | 64-256 |

Tile sizes are the largest that fit a ~6 GB CPU box per architecture - see
the CPU OOM notes in the README (`-t` per arch, plus `MALLOC_ARENA_MAX=1`
for the long 8x runs). `8x-*` folders show `-s 4` output (the model is 8x,
final scale is 4x).
