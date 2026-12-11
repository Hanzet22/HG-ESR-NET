# Repo Test - Before / After

Every demo input in `inputs/` upscaled by each bundled comparison model,
rendered with the universal loader using `-s 4 --fp32` on CPU (tile size
per architecture, see each section). All images below use relative paths -
they resolve to whatever branch you are viewing this file on.

Open each "Before" image next to its "After" to compare sharpness,
texture, and edge quality.

---

## `4x-pix-span`

- **Architecture:** SPAN
- **Native scale:** 4x
- **Tile used on CPU:** `-t 512` (largest that fits a ~6 GB box)
- **Command shape:** `python inference_realesrgan.py -i inputs/ -o results/ --model_path <model> -s 4 --fp32 -t 512`

| Before | After |
|---|---|
| <img src="inputs/3D_Furry_Kimi.png" width="400"> | <img src="Comparison/4x-pix-span/3D_Furry_Kimi.png" width="400"> |
| <img src="inputs/Bro_Face.jpg" width="400"> | <img src="Comparison/4x-pix-span/Bro_Face.png" width="400"> |
| <img src="inputs/Bro_Face_RGBA_BW.png" width="400"> | <img src="Comparison/4x-pix-span/Bro_Face_RGBA_BW.png" width="400"> |
| <img src="inputs/Dragon_OC.jpg" width="400"> | <img src="Comparison/4x-pix-span/Dragon_OC.png" width="400"> |
| <img src="inputs/FurMony_New_Arrival_Characters.jpg" width="400"> | <img src="Comparison/4x-pix-span/FurMony_New_Arrival_Characters.png" width="400"> |
| <img src="inputs/Hall_TKJ.jpg" width="400"> | <img src="Comparison/4x-pix-span/Hall_TKJ.png" width="400"> |
| <img src="inputs/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.jpg" width="400"> | <img src="Comparison/4x-pix-span/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.png" width="400"> |

## `4x-Nomos2`

- **Architecture:** RealPLKSR (dySample)
- **Native scale:** 4x
- **Tile used on CPU:** `-t 256` (largest that fits a ~6 GB box)
- **Command shape:** `python inference_realesrgan.py -i inputs/ -o results/ --model_path <model> -s 4 --fp32 -t 256`

| Before | After |
|---|---|
| <img src="inputs/3D_Furry_Kimi.png" width="400"> | <img src="Comparison/4x-Nomos2/3D_Furry_Kimi.png" width="400"> |
| <img src="inputs/Bro_Face.jpg" width="400"> | <img src="Comparison/4x-Nomos2/Bro_Face.png" width="400"> |
| <img src="inputs/Bro_Face_RGBA_BW.png" width="400"> | <img src="Comparison/4x-Nomos2/Bro_Face_RGBA_BW.png" width="400"> |
| <img src="inputs/Dragon_OC.jpg" width="400"> | <img src="Comparison/4x-Nomos2/Dragon_OC.png" width="400"> |
| <img src="inputs/FurMony_New_Arrival_Characters.jpg" width="400"> | <img src="Comparison/4x-Nomos2/FurMony_New_Arrival_Characters.png" width="400"> |
| <img src="inputs/Hall_TKJ.jpg" width="400"> | <img src="Comparison/4x-Nomos2/Hall_TKJ.png" width="400"> |
| <img src="inputs/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.jpg" width="400"> | <img src="Comparison/4x-Nomos2/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.png" width="400"> |

## `4x-UltraSharpV2`

- **Architecture:** DAT
- **Native scale:** 4x
- **Tile used on CPU:** `-t 256` (largest that fits a ~6 GB box)
- **Command shape:** `python inference_realesrgan.py -i inputs/ -o results/ --model_path <model> -s 4 --fp32 -t 256`

| Before | After |
|---|---|
| <img src="inputs/3D_Furry_Kimi.png" width="400"> | <img src="Comparison/4x-UltraSharpV2/3D_Furry_Kimi.png" width="400"> |
| <img src="inputs/Bro_Face.jpg" width="400"> | <img src="Comparison/4x-UltraSharpV2/Bro_Face.png" width="400"> |
| <img src="inputs/Bro_Face_RGBA_BW.png" width="400"> | <img src="Comparison/4x-UltraSharpV2/Bro_Face_RGBA_BW.png" width="400"> |
| <img src="inputs/Dragon_OC.jpg" width="400"> | <img src="Comparison/4x-UltraSharpV2/Dragon_OC.png" width="400"> |
| <img src="inputs/FurMony_New_Arrival_Characters.jpg" width="400"> | <img src="Comparison/4x-UltraSharpV2/FurMony_New_Arrival_Characters.png" width="400"> |
| <img src="inputs/Hall_TKJ.jpg" width="400"> | <img src="Comparison/4x-UltraSharpV2/Hall_TKJ.png" width="400"> |
| <img src="inputs/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.jpg" width="400"> | <img src="Comparison/4x-UltraSharpV2/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.png" width="400"> |

## `4x-PBRify`

- **Architecture:** DAT
- **Native scale:** 4x
- **Tile used on CPU:** `-t 256` (largest that fits a ~6 GB box)
- **Command shape:** `python inference_realesrgan.py -i inputs/ -o results/ --model_path <model> -s 4 --fp32 -t 256`

| Before | After |
|---|---|
| <img src="inputs/3D_Furry_Kimi.png" width="400"> | <img src="Comparison/4x-PBRify/3D_Furry_Kimi.png" width="400"> |
| <img src="inputs/Bro_Face.jpg" width="400"> | <img src="Comparison/4x-PBRify/Bro_Face.png" width="400"> |
| <img src="inputs/Bro_Face_RGBA_BW.png" width="400"> | <img src="Comparison/4x-PBRify/Bro_Face_RGBA_BW.png" width="400"> |
| <img src="inputs/Dragon_OC.jpg" width="400"> | <img src="Comparison/4x-PBRify/Dragon_OC.png" width="400"> |
| <img src="inputs/FurMony_New_Arrival_Characters.jpg" width="400"> | <img src="Comparison/4x-PBRify/FurMony_New_Arrival_Characters.png" width="400"> |
| <img src="inputs/Hall_TKJ.jpg" width="400"> | <img src="Comparison/4x-PBRify/Hall_TKJ.png" width="400"> |
| <img src="inputs/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.jpg" width="400"> | <img src="Comparison/4x-PBRify/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.png" width="400"> |

## `8x-TGHQFace`

- **Architecture:** ESRGAN
- **Native scale:** 8x (shown at 4x)
- **Tile used on CPU:** `-t 64-128` (largest that fits a ~6 GB box)
- **Command shape:** `python inference_realesrgan.py -i inputs/ -o results/ --model_path <model> -s 4 --fp32 -t 64`

| Before | After |
|---|---|
| <img src="inputs/3D_Furry_Kimi.png" width="400"> | <img src="Comparison/8x-TGHQFace/3D_Furry_Kimi.png" width="400"> |
| <img src="inputs/Bro_Face.jpg" width="400"> | <img src="Comparison/8x-TGHQFace/Bro_Face.png" width="400"> |
| <img src="inputs/Bro_Face_RGBA_BW.png" width="400"> | <img src="Comparison/8x-TGHQFace/Bro_Face_RGBA_BW.png" width="400"> |
| <img src="inputs/Dragon_OC.jpg" width="400"> | <img src="Comparison/8x-TGHQFace/Dragon_OC.png" width="400"> |
| <img src="inputs/FurMony_New_Arrival_Characters.jpg" width="400"> | <img src="Comparison/8x-TGHQFace/FurMony_New_Arrival_Characters.png" width="400"> |
| <img src="inputs/Hall_TKJ.jpg" width="400"> | <img src="Comparison/8x-TGHQFace/Hall_TKJ.png" width="400"> |
| <img src="inputs/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.jpg" width="400"> | <img src="Comparison/8x-TGHQFace/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.png" width="400"> |

## `8x-SwinIR`

- **Architecture:** SwinIR-M (classicalSR-DF2K)
- **Native scale:** 8x (shown at 4x)
- **Tile used on CPU:** `-t 64-256` (largest that fits a ~6 GB box)
- **Command shape:** `python inference_realesrgan.py -i inputs/ -o results/ --model_path <model> -s 4 --fp32 -t 64`

| Before | After |
|---|---|
| <img src="inputs/3D_Furry_Kimi.png" width="400"> | <img src="Comparison/8x-SwinIR/3D_Furry_Kimi.png" width="400"> |
| <img src="inputs/Bro_Face.jpg" width="400"> | <img src="Comparison/8x-SwinIR/Bro_Face.png" width="400"> |
| <img src="inputs/Bro_Face_RGBA_BW.png" width="400"> | <img src="Comparison/8x-SwinIR/Bro_Face_RGBA_BW.png" width="400"> |
| <img src="inputs/Dragon_OC.jpg" width="400"> | <img src="Comparison/8x-SwinIR/Dragon_OC.png" width="400"> |
| <img src="inputs/FurMony_New_Arrival_Characters.jpg" width="400"> | <img src="Comparison/8x-SwinIR/FurMony_New_Arrival_Characters.png" width="400"> |
| <img src="inputs/Hall_TKJ.jpg" width="400"> | <img src="Comparison/8x-SwinIR/Hall_TKJ.png" width="400"> |
| <img src="inputs/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.jpg" width="400"> | <img src="Comparison/8x-SwinIR/Photo_of_Gintan_Standing_in_the_Middle_of_the_City_at_Night.png" width="400"> |
