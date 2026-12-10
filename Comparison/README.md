# Comparison

Plain upscaled results ("after" images) for every demo input in `inputs/`,
one file per model - no side-by-side before/after composites, so each image
stays a clean, editable output. Kept in the repo so they can be edited and
reused freely. Three demo inputs are not the maintainer's own work - see the
"Demo images & derived media" section in [ATTRIBUTIONS.md](../ATTRIBUTIONS.md)
for their sources; everything else here derives from the maintainer's own
photos.

## Layout

- `4x-PurePhoto-RealPLSKR/` - [4x-PurePhoto-RealPLSKR](https://openmodeldb.info/models/4x-PurePhoto-RealPLSKR)
  (OpenModelDB, PLKSR, 4x) covers all 7 demo inputs.
- `8x-BoyMeBob-Redux/` - [8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux)
  (OpenModelDB, ESRGAN, 8x) covers all 7 demo inputs. The larger ones (up to a
  113 MP output) only fit in constrained CPU memory since V1.3.16, which made
  tiled runs paste straight into the final-dtype canvas; on this class of
  machine use `--tile 128` (or smaller) for high-scale models - a single
  8x tile's forward pass is the biggest allocation left.

Each file is named after its input (`<input-stem>.png`) and downscaled to a
1600 px long edge to keep the repo light - the originals were larger. To
compare, open the matching file from `inputs/` next to it. Regenerate
anything at full resolution with:

```bash
python inference_realesrgan.py --model_path weights/<model>.pth -i inputs -o results \
    --fp32 --tile 128
```

Results land in `results/` as `<name>_out.<ext>` at the model's native scale
(4x for the PLKSR, 8x for the ESRGAN). Drop `--tile 128` on GPUs or
larger-memory machines.
