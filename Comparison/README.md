# Comparison

Before/after comparisons of every demo input in `inputs/`, generated with the
`--compare` flag (left = original resized to the result's height, right =
upscaled, white separator column between them). Kept in the repo so they can
be edited and reused freely.

## Layout

- `4x-PurePhoto-RealPLSKR/` - [4x-PurePhoto-RealPLSKR](https://openmodeldb.info/models/4x-PurePhoto-RealPLSKR)
  (OpenModelDB, PLKSR, 4x) covers all 7 demo inputs.
- `8x-BoyMeBob-Redux/` - [8x-BoyMeBob-Redux](https://openmodeldb.info/models/8x-BoyMeBob-Redux)
  (OpenModelDB, ESRGAN, 8x) covers the two inputs whose 8x output fits in
  constrained CPU memory (~12 MP); the larger ones need more RAM or a GPU and
  are not included.

Each file is downscaled to a 1600 px long edge to keep the repo light - the
originals were larger. Regenerate anything at full resolution with:

```bash
python inference_realesrgan.py --model_path weights/<model>.pth -i inputs -o results \
    --outscale <model-scale> --fp32 --tile 256 --compare
```

The comparison image is written next to the result as `<name>_compare.png`.
