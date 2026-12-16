"""Convert the official SOUP-GAN TensorFlow SavedModels to PyTorch state dicts.

The official release (Mayo-Radiology-Informatics-Lab/SOUP-GAN, BSD-3-Clause)
ships `Thick-to-thin` and `Thin-to-thin` TF SavedModels; the networks are the
thin_from_thick keras graphs transcribed in realesrgan/archs2/soupgan_arch.py.

Usage:
    python scripts/convert_soupgan_tf.py /path/to/Thick-to-thin soupgan_thick_to_thin.pth
    python scripts/convert_soupgan_tf.py /path/to/Thin-to-thin  soupgan_thin_to_thin.pth

Requires tensorflow (CPU build is enough) only for the conversion run - the
converted .pth loads into the PyTorch arch without TF installed.
"""

import sys


def convert(saved_model_dir, out_path):
    import torch
    import tensorflow as tf  # conversion-time only

    sm = tf.saved_model.load(saved_model_dir)
    state_dict = {}
    for v in sm.variables:
        name = v.name  # e.g. 'conv3d_12/kernel:0'
        if name.endswith(':0'):
            name = name[:-2]
        if '/' not in name:
            continue
        layer, kind = name.rsplit('/', 1)
        if kind not in ('kernel', 'bias'):
            continue
        arr = v.numpy()
        if kind == 'kernel':
            # TF Conv3D kernel (kD,kH,kW,in,out) -> torch (out,in,kD,kH,kW)
            t = torch.from_numpy(arr).permute(4, 3, 0, 1, 2).contiguous()
        else:
            t = torch.from_numpy(arr.copy())
        state_dict[f'{layer}.weight' if kind == 'kernel' else f'{layer}.bias'] = t

    torch.save(state_dict, out_path)
    print(f'wrote {len(state_dict)} tensors -> {out_path}')
    for k in sorted(state_dict.keys())[:6]:
        print(' ', k, tuple(state_dict[k].shape))
    return state_dict


if __name__ == '__main__':
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    convert(sys.argv[1], sys.argv[2])
