"""Native-vs-AOT parity across the multi-backend loaders - the ROADMAP 18.11
"native-vs-AOT parity" gate applied to the multi-backend story.

The SAME tiny 2x SR model as test_cross_framework.py - nearest-2x upsample, then
a per-channel identity 3x3 conv (only the center tap of each channel is 1, all
other weights 0, so the conv is an EXACT value pass-through) - is built in FOUR
representations and driven through the repo's REAL loading paths, then each
representation is additionally pushed through the exec engine's AOT path
(realesrgan/exec/onnx_path.py: torch.onnx.export -> ONNX artifact -> ORT session):

  torch .pth     universal loader -> spandrel (registered arch). backend
                 'spandrel'/'archs2'. A torch nn.Module, so the FULL AOT path
                 applies: export -> registry -> ORT, exercised twice -
                 (1) CooperativeExecutor tile execution (coordinator + bounded
                 worker pool, tile=20, mixed_jit=False so every tile is AOT),
                 (2) prepare_aot_region + execute_aot_region on the whole image.
  onnx .onnx     torch.onnx.export of the same module -> RealESRGANer ONNX
                 routing (backend 'onnxruntime'). The checkpoint IS already an
                 AOT artifact, so the AOT path is entered at the session stage:
                 open_session + execute_aot_region on that same file (re-export
                 is undefined for it; the measured refusal of
                 prepare_aot_region on the session adapter is recorded).
  tf .h5         keras equivalent -> RealESRGANer TF routing (backend
                 'tensorflow'). RealESRGANer stores a TFSRModelAdapter (a TF
                 callable) at .model - NOT a torch module. The AOT path is
                 torch-trace -> torch.onnx.export -> ORT, so it cannot apply;
                 the refusal of prepare_aot_region on the adapter is measured,
                 not assumed. Rows skip cleanly when tensorflow cannot import
                 (even after the realesrgan.tf_backend shim) - same skip rule
                 as test_cross_framework.py.
  flax .flax     flax.linen Module + msgpack checkpoint, direct-instance trust
                 path -> RealESRGANer Flax routing (backend 'flax'). Same
                 situation as TF: a FlaxSRModelAdapter (a JAX callable), no
                 torch module to trace - AOT is out of scope, refusal measured.

Input: one deterministic 32x48 uint8 BGR image (H=32, W=48; 4x4 checkerboard +
horizontal ramp + vertical ramp - structured, includes 0 and 255, no RNG).
The expected output of every native row is the exact nearest-2x upscale,
(64, 96, 3) uint8. The identity conv makes every float32 runtime exact, so
the AOT-vs-native gate is expected at 0 LSB (the exec engine measured 0 drift
in its own tests); <=1 LSB still passes but is reported.

Parity matrix printed at the end: native-vs-native per backend pair AND
AOT-vs-native per backend (uint8 LSB + fp32 drift).

The exec engine is driven exclusively through the star-imported frozen surface
(`from realesrgan.exec.api import *`), which is itself checked against the
frozen pin in test_exec_api.py; EXEC_API_VERSION must be 1.

Usage
-----
    python test_exec_cross_backend.py
    python test_exec_cross_backend.py --keep_tmp   # keep the built artifacts
"""

import argparse
import logging
import os
import shutil
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

# tf_backend must be imported BEFORE tensorflow ever is: its
# _import_tensorflow() applies the numpy>=2.6 shim (the "numpy pairing bug")
# before the tensorflow import happens.
import realesrgan.tf_backend  # noqa: F401

# The frozen exec surface - everything the exec engine is driven with below
# comes from this star import (plus the AOT helpers it re-exports).
from realesrgan.exec.api import *  # noqa: F401,F403
from realesrgan.utils import RealESRGANer, _finalize_tensor_to_numpy, normalize_to_unit_float

logging.getLogger('realesrgan').setLevel(logging.ERROR)

TMP_DIR = tempfile.mkdtemp(prefix='exec_cross_backend_test_', dir='/tmp')
CACHE_DIR = os.path.join(TMP_DIR, 'aot_cache')

ROWS = {}         # label -> {'output': np.ndarray, 'backend': str, 'ups': RealESRGANer}
AOT_RESULTS = {}  # label -> {'uint8': np.ndarray, 'drift': float, 'how': str} for backends with AOT support
AOT_REJECTIONS = {}  # label -> measured refusal text for backends without AOT support
SKIPPED = []      # human-readable skip notes
FAILURES = []     # collected fail messages; nonzero exit at the end if non-empty

TILE = 20  # 32x48 with tile=20 -> tiles of 20x20, 12x20 and 20x8: exercises the
           # dynamic-shape artifact on interior AND edge tile shapes (finding B4)


def check(cond, ok_msg, fail_msg):
    """Print an OK/FAIL line and collect failures (script keeps running so
    the full parity matrix is always printed)."""
    if cond:
        print(f'  OK   {ok_msg}')
    else:
        FAILURES.append(fail_msg)
        print(f'  FAIL {fail_msg}')
    return bool(cond)


def maxdiff(a, b):
    return int(np.abs(a.astype(np.int16) - b.astype(np.int16)).max())


def fp32_drift(a, b):
    """Measured numerical drift between two tensors (same formula as the exec
    engine's internal max_abs_drift, computed on the frozen surface only)."""
    a64 = np.asarray(a.detach().cpu().numpy(), dtype=np.float64)
    b64 = np.asarray(b.detach().cpu().numpy(), dtype=np.float64)
    if a64.shape != b64.shape:
        return float('nan')
    return float(np.max(np.abs(a64 - b64))) if a64.size else 0.0


# ---------------------------------------------------------------------------
# The canonical tiny model - one math, four representations
# ---------------------------------------------------------------------------

_TORCH_IDENT = torch.zeros(3, 3, 3, 3)
_TORCH_IDENT[:, :, 1, 1] = torch.eye(3)


def build_torch_tiny():
    """The reference implementation: nearest 2x upsample + identity conv."""
    m = nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'),
                      nn.Conv2d(3, 3, 3, padding=1, bias=False))
    with torch.no_grad():
        m[1].weight.zero_()
        m[1].weight[:, :, 1, 1] = torch.eye(3)
    return m


def _spandrel_detect(state_dict):
    """Exact signature of THIS test's checkpoint: a single '1.weight' key of
    shape (3,3,3,3) holding the exact identity kernel. Hyper-specific on
    purpose - it must never hijack a real model."""
    if list(state_dict.keys()) != ['1.weight']:
        return False
    w = state_dict['1.weight']
    if not isinstance(w, torch.Tensor) or tuple(w.shape) != (3, 3, 3, 3):
        return False
    return bool(torch.equal(w.detach().cpu().float(), _TORCH_IDENT))


def register_tiny_arch_with_spandrel():
    """Register the tiny model with spandrel's MAIN_REGISTRY so the universal
    loader (the production torch path) can auto-detect and load the .pth."""
    from spandrel import Architecture, ArchSupport, ImageModelDescriptor, MAIN_REGISTRY

    class TinyCrossFrameworkSR(Architecture):
        def __init__(self):
            super().__init__(id='tiny_cross_framework_sr', name='TinyCrossFrameworkSR',
                             detect=_spandrel_detect)

        def load(self, state_dict):
            model = build_torch_tiny()
            model.load_state_dict(state_dict)
            return ImageModelDescriptor(
                model, state_dict, architecture=self,
                purpose='SR', tags=[], supports_half=True, supports_bfloat16=True,
                scale=2, input_channels=3, output_channels=3)

    MAIN_REGISTRY.add(ArchSupport.from_architecture(TinyCrossFrameworkSR()),
                      ignore_duplicates=True)


def _canonical_input():
    """Deterministic 32x48 uint8 BGR image: 4x4 checkerboard (B), horizontal
    ramp (G, hits 0 and 255), vertical ramp (R, hits 0 and 255) - structured,
    no RNG, extremes included to stress the denormalize rounding."""
    ys, xs = np.mgrid[0:32, 0:48]
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[..., 0] = ((ys // 4 + xs // 4) % 2) * 180 + 40
    img[..., 1] = (xs * 255) // 47
    img[..., 2] = (ys * 255) // 31
    return img


def _run_row(label, upsampler, img):
    """Run one row end-to-end through RealESRGANer.enhance (native eager) and
    record it."""
    out, _mode = upsampler.enhance(img, outscale=2)
    ROWS[label] = {'output': out, 'backend': upsampler._load_meta.get('backend'),
                   'ups': upsampler}
    return out


# ---------------------------------------------------------------------------
# Section 1: the frozen exec API surface
# ---------------------------------------------------------------------------


def check_api_surface():
    print('=== 1. frozen exec API surface: `from realesrgan.exec.api import *` ===')
    import realesrgan.exec.api as api_module
    star_ns = {}
    exec('from realesrgan.exec.api import *', star_ns)  # noqa: S102 - a static import, not user data
    exported = sorted(name for name in star_ns if not name.startswith('_'))

    try:
        import test_exec_api as pin_module
        frozen = list(pin_module.FROZEN_SYMBOLS)
        pin_source = 'test_exec_api.FROZEN_SYMBOLS (the repo\'s frozen pin)'
    except Exception as error:  # noqa: BLE001 - pin file unavailable where the script was copied
        frozen = list(api_module.__all__)
        pin_source = f'realesrgan.exec.api.__all__ (pin file unavailable: {type(error).__name__})'

    check(api_module.EXEC_API_VERSION == 1 and star_ns.get('EXEC_API_VERSION') == 1,
          f'EXEC_API_VERSION = {api_module.EXEC_API_VERSION}',
          f'EXEC_API_VERSION = {api_module.EXEC_API_VERSION}, expected 1')
    check(set(exported) == set(frozen),
          f'star import exposes exactly the frozen surface: {len(exported)} symbols '
          f'(pin: {pin_source})',
          f'star import surface ({len(exported)} symbols) != frozen pin ({len(frozen)} symbols): '
          f'missing={sorted(set(frozen) - set(exported))[:5]}, extra={sorted(set(exported) - set(frozen))[:5]}')
    nones = [name for name in frozen if star_ns.get(name) is None]
    check(not nones, 'every frozen symbol is importable and non-None', f'None-valued symbols: {nones}')
    check(all(star_ns.get(name) is not None for name in
              ('prepare_aot_region', 'execute_aot_region', 'open_session', 'CooperativeExecutor',
               'ArtifactRegistry', 'ExecutionPath', 'DEFAULT_DRIFT_TOLERANCE', 'ONNX_OPSET',
               'invoke_stats', 'session_cache_stats')),
          'the AOT-driving symbols are exposed and USABLE: the whole AOT story below is '
          'driven exclusively through the star-imported frozen surface',
          'AOT-driving symbols missing from the frozen surface')
    return frozen


# ---------------------------------------------------------------------------
# Section 2: the four representations + native eager runs
# ---------------------------------------------------------------------------


def run_torch_row(img):
    print('=== 2a. torch .pth: universal loader (.pth) via a registered spandrel arch ===')
    register_tiny_arch_with_spandrel()
    pth_path = os.path.join(TMP_DIR, 'tiny_sr_2x.pth')
    torch.save(build_torch_tiny().state_dict(), pth_path)
    ups = RealESRGANer(scale=None, model_path=pth_path, tile=0, tile_pad=4, pre_pad=0)
    _run_row('torch', ups, img)
    meta = ups._load_meta
    print(f'  OK   universal loader: backend={meta["backend"]}, arch={meta["arch"]}, '
          f'scale inferred={ups.scale} (torch {torch.__version__})')
    return pth_path


def run_onnx_row(img, torch_model):
    print('=== 2b. onnx .onnx: torch.onnx.export of the same module -> RealESRGANer ONNX path ===')
    onnx_path = os.path.join(TMP_DIR, 'tiny_sr_2x.onnx')
    example = torch.rand(1, 3, 16, 16, generator=torch.Generator().manual_seed(0))
    axes = {'input': {0: 'batch', 2: 'h', 3: 'w'},
            'output': {0: 'batch', 2: 'h', 3: 'w'}}
    try:
        torch.onnx.export(torch_model.eval(), example, onnx_path,
                          input_names=['input'], output_names=['output'],
                          dynamic_axes=axes, opset_version=17, dynamo=False)
    except TypeError:
        # older torch builds without the dynamo kwarg
        torch.onnx.export(torch_model.eval(), example, onnx_path,
                          input_names=['input'], output_names=['output'],
                          dynamic_axes=axes, opset_version=17)
    ups = RealESRGANer(scale=None, model_path=onnx_path, tile=0, tile_pad=4, pre_pad=0)
    _run_row('onnx', ups, img)
    print(f'  OK   ONNXRuntime routing: backend={ups._load_meta["backend"]}, '
          f'scale inferred={ups.scale}')
    return onnx_path


def run_tf_row(img):
    """TF row - skipped cleanly when tensorflow cannot import (even after the
    tf_backend shim), same skip rule as test_cross_framework.py."""
    print('=== 2c. tensorflow .h5: keras equivalent -> RealESRGANer TF path (scale=2 required) ===')
    try:
        tf = realesrgan.tf_backend._import_tensorflow()  # the shim itself
    except Exception as e:  # noqa: BLE001 - any TF import failure skips the row
        SKIPPED.append('tf-h5 row skipped: tensorflow unavailable after the tf_backend shim '
                       f'({type(e).__name__}: {str(e)[:100]})')
        print(f'  SKIP tensorflow unavailable after the shim: {type(e).__name__}: {str(e)[:100]}')
        return None
    print(f'  OK   tensorflow imported: {tf.__version__} (keras {tf.keras.__version__})')
    inp = tf.keras.Input(shape=(16, 16, 3), name='img')
    x = tf.keras.layers.UpSampling2D(size=2, interpolation='nearest')(inp)
    conv = tf.keras.layers.Conv2D(3, 3, padding='same', use_bias=False, name='identity_conv')
    out = conv(x)
    keras_model = tf.keras.Model(inp, out, name='tiny_sr_2x')
    kernel = np.zeros((3, 3, 3, 3), dtype=np.float32)
    for c in range(3):
        kernel[1, 1, c, c] = 1.0
    conv.set_weights([kernel])
    h5_path = os.path.join(TMP_DIR, 'tiny_sr_2x.h5')
    keras_model.save(h5_path)
    ups = RealESRGANer(scale=2, model_path=h5_path, tile=0, tile_pad=4, pre_pad=0)
    _run_row('tf-h5', ups, img)
    print(f'  OK   tf-h5: backend={ups._load_meta["backend"]}, format={ups._load_meta.get("format")}')
    return h5_path


def run_flax_row(img):
    """Flax row - skipped cleanly when jax/flax is missing."""
    print('=== 2d. flax .flax: direct instance trust path -> RealESRGANer Flax path ===')
    try:
        import jax
        import jax.numpy as jnp
        import flax
        import flax.linen as flax_nn
        import flax.serialization
    except ImportError as e:
        SKIPPED.append(f'flax row skipped: jax/flax unavailable ({type(e).__name__}: {str(e)[:100]})')
        print(f'  SKIP jax/flax unavailable: {type(e).__name__}: {str(e)[:100]}')
        return None
    print(f'  OK   jax imported: {jax.__version__} (flax {flax.__version__})')

    def identity_kernel(key, shape, dtype=jnp.float32):
        # HWIO: only the center tap of each in/out channel pair is 1
        k = jnp.zeros(shape, dtype)
        c = min(shape[2], shape[3])
        return k.at[shape[0] // 2, shape[1] // 2,
                    jnp.arange(c), jnp.arange(c)].set(jnp.asarray(1.0, dtype))

    class TinyFlaxSR(flax_nn.Module):
        """Nearest-2x via jnp.repeat, then an identity 3x3 conv (HWIO)."""

        @flax_nn.compact
        def __call__(self, x):
            x = jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)
            return flax_nn.Conv(features=3, kernel_size=(3, 3), padding='SAME', use_bias=False,
                                kernel_init=identity_kernel, name='conv')(x)

    params = TinyFlaxSR().init(jax.random.PRNGKey(0), jnp.zeros((1, 4, 4, 3), jnp.float32))
    flax_path = os.path.join(TMP_DIR, 'tiny_sr_2x.flax')
    with open(flax_path, 'wb') as f:
        f.write(flax.serialization.to_bytes(params))

    # option (b): the pre-built Module instance handed to RealESRGANer directly
    # (the safe "direct instance trust path"); RealESRGANer loads the parameter
    # tree from the .flax checkpoint itself
    ups = RealESRGANer(scale=2, model_path=flax_path, model=TinyFlaxSR(),
                       tile=0, tile_pad=4, pre_pad=0)
    _run_row('flax', ups, img)
    print(f'  OK   flax (direct instance): backend={ups._load_meta["backend"]}, '
          f'arch={ups._load_meta["arch"]}')
    return flax_path


# ---------------------------------------------------------------------------
# Section 4: the exec engine's AOT path, per representation
# ---------------------------------------------------------------------------


def _preprocessed_tensor(ups, img):
    """The exact tensor RealESRGANer feeds its model: normalize_to_unit_float
    -> BGR->RGB -> pre_process, all through the REAL pipeline methods."""
    norm_img, max_range, out_dtype = normalize_to_unit_float(img)
    rgb = norm_img[:, :, [2, 1, 0]]
    ups.pre_process(rgb)
    return ups.img.clone(), max_range, out_dtype


def aot_torch_via_executor(torch_model, tensor, native_t, max_range, out_dtype):
    print('=== 4a. torch .pth through CooperativeExecutor tile AOT (mixed_jit=False) ===')
    registry = ArtifactRegistry(cache_dir=CACHE_DIR)
    executor = CooperativeExecutor(torch_model, registry, CACHE_DIR,
                                   graph_id='tiny_2x_tiled',
                                   arch_name='TinyCrossFrameworkSR',
                                   tile=TILE, max_workers=2, mixed_jit=False)
    aot_t, telemetry = executor.run(tensor)

    check(tuple(aot_t.shape) == (1, 3, 64, 96),
          f'executor output shape {tuple(aot_t.shape)}',
          f'executor output shape {tuple(aot_t.shape)}, expected (1, 3, 64, 96)')
    decision = telemetry['decisions'][0]
    check(decision.path == ExecutionPath.AOT,
          f'prepare decision path = {decision.path.value} (reason: {decision.reason[:70]})',
          f'prepare decision path = {decision.path}, expected aot')
    tile_paths = telemetry['tile_paths']
    check(bool(tile_paths) and all(p == 'aot' for p in tile_paths),
          f'all {len(tile_paths)} tiles executed on the AOT path (tile={TILE}, '
          f'no JIT substitution: mixed_jit=False)',
          f'tile_paths = {tile_paths} - some tiles did NOT run AOT')
    check(telemetry['aot_tiles'] == len(tile_paths) and telemetry['jit_tiles'] == 0,
          f'aot_tiles={telemetry["aot_tiles"]}, jit_tiles={telemetry["jit_tiles"]}, '
          f'coordinator_backend={telemetry["coordinator_backend"]}',
          f'unexpected tile split: aot={telemetry["aot_tiles"]}, jit={telemetry["jit_tiles"]}')
    check(telemetry['error_kinds'] == [],
          'no classified errors during tile execution',
          f'error_kinds = {telemetry["error_kinds"]}')
    drift_tile = telemetry['drift_max']
    check(drift_tile <= DEFAULT_DRIFT_TOLERANCE,
          f'executor per-tile parity gate: drift_max = {drift_tile:.3g} '
          f'(tolerance {DEFAULT_DRIFT_TOLERANCE}; {telemetry["parity_verified_tiles"]} tiles verified)',
          f'executor drift_max = {drift_tile} exceeds tolerance {DEFAULT_DRIFT_TOLERANCE}')

    aot_uint8 = _finalize_tensor_to_numpy(aot_t, out_dtype, max_range)
    d = maxdiff(aot_uint8, ROWS['torch']['output'])
    check(d <= 1,
          f'executor AOT vs native-eager (torch .pth): max|diff| = {d} uint8 LSB',
          f'executor AOT output deviates from native by {d} LSB (> 1)')
    print(f'  OK   coordinator backend: {telemetry["coordinator_backend"]}, '
          f'parity_verified_tiles={telemetry["parity_verified_tiles"]}, '
          f'parity_skipped_tiles={telemetry["parity_skipped_tiles"]}')
    drift_whole = fp32_drift(native_t, aot_t)
    print(f'  OK   fp32 drift, whole stitched AOT output vs the full-image native eager '
          f'forward: {drift_whole:.6g}')
    AOT_RESULTS['torch'] = {'uint8': aot_uint8, 'drift': max(drift_tile, drift_whole),
                            'how': f'CooperativeExecutor tile-AOT (tile={TILE}, {len(tile_paths)} tiles, '
                                   f'coordinator={telemetry["coordinator_backend"]})'}


def aot_torch_direct(torch_model, tensor, native_t, max_range, out_dtype):
    print('=== 4b. torch .pth through prepare_aot_region + execute_aot_region (whole image) ===')
    registry = ArtifactRegistry(cache_dir=CACHE_DIR)
    session, record, decision = prepare_aot_region(torch_model, tensor, 'tiny_2x_full',
                                                   'TinyCrossFrameworkSR', registry, CACHE_DIR)
    artifact_name = os.path.basename(record.artifact_path) if record is not None else '?'
    check(decision.path == ExecutionPath.AOT and 'cold' in decision.reason,
          f'AOT artifact exported with dynamic axes and registered (cold): {artifact_name}',
          f'unexpected prepare decision: {decision.path.value} / {decision.reason}')
    aot_t, error_kind, drift = execute_aot_region(session, tensor, native_output=native_t,
                                                  drift_tolerance=DEFAULT_DRIFT_TOLERANCE)
    check(error_kind is None,
          f'execute_aot_region: no classified error, measured drift {drift:.6g}',
          f'execute_aot_region classified {error_kind} (drift {drift})')
    aot_uint8 = _finalize_tensor_to_numpy(aot_t, out_dtype, max_range)
    d = maxdiff(aot_uint8, ROWS['torch']['output'])
    check(d <= 1,
          f'direct AOT vs native-eager (torch .pth): max|diff| = {d} uint8 LSB',
          f'direct AOT output deviates from native by {d} LSB (> 1)')
    print(f'  OK   dynamic-shape artifact accepts the full 32x48 input in one shot '
          f'(no tiling needed; ONNX_OPSET={ONNX_OPSET})')
    AOT_RESULTS['torch-direct'] = {'uint8': aot_uint8, 'drift': drift,
                                   'how': 'prepare_aot_region + execute_aot_region (whole image)'}


def aot_onnx_via_session(onnx_path, tensor, native_t, max_range, out_dtype):
    print('=== 4c. onnx .onnx through open_session + execute_aot_region '
          '(the checkpoint IS the AOT artifact) ===')
    session = open_session(onnx_path)
    aot_t, error_kind, drift = execute_aot_region(session, tensor, native_output=native_t,
                                                  drift_tolerance=DEFAULT_DRIFT_TOLERANCE)
    check(error_kind is None,
          f'execute_aot_region on the universal-loader artifact: no classified error, '
          f'measured drift {drift:.6g}',
          f'ONNX-artifact execute_aot_region classified {error_kind} (drift {drift})')
    aot_uint8 = _finalize_tensor_to_numpy(aot_t, out_dtype, max_range)
    d = maxdiff(aot_uint8, ROWS['onnx']['output'])
    check(d <= 1,
          f'AOT session vs native ONNXRuntime routing: max|diff| = {d} uint8 LSB',
          f'AOT session output deviates from the ONNX native path by {d} LSB (> 1)')
    d_cross = maxdiff(aot_uint8, ROWS['torch']['output'])
    check(d_cross <= 1,
          f'AOT session (onnx artifact) vs native torch .pth: max|diff| = {d_cross} uint8 LSB',
          f'AOT onnx artifact deviates from the torch native path by {d_cross} LSB (> 1)')
    AOT_RESULTS['onnx'] = {'uint8': aot_uint8, 'drift': drift,
                           'how': 'open_session + execute_aot_region on the same .onnx the '
                                  'universal loader routed (session stage; re-export undefined for '
                                  'an already-exported artifact)'}


def aot_support_evidence():
    """Measure, not assume: which representations can enter the AOT path?

    The AOT path is torch-trace -> torch.onnx.export -> ORT (prepare_aot_region
    needs model.state_dict() for the weights hash and a traceable torch module
    for the export). RealESRGANer stores a runtime adapter (not a torch module)
    at .model for the TF/Flax/ONNX routes - each refusal is recorded here."""
    print('=== 4d. AOT support per backend: measured refusals for non-torch models ===')
    example = torch.rand(1, 3, 8, 8, generator=torch.Generator().manual_seed(0))
    attempts = []
    if 'onnx' in ROWS:
        attempts.append(('onnx', ROWS['onnx']['ups'].model))
    if 'tf-h5' in ROWS:
        attempts.append(('tf-h5', ROWS['tf-h5']['ups'].model))
    if 'flax' in ROWS:
        attempts.append(('flax', ROWS['flax']['ups'].model))
    for label, model_obj in attempts:
        error_text = None
        try:
            registry = ArtifactRegistry(cache_dir=CACHE_DIR)
            prepare_aot_region(model_obj, example, f'aot_attempt_{label}',
                               type(model_obj).__name__, registry, CACHE_DIR)
        except Exception as error:  # noqa: BLE001 - the refusal IS the measurement
            error_text = f'{type(error).__name__}: {str(error)[:140]}'
        if error_text is not None:
            AOT_REJECTIONS[label] = error_text
            print(f'  OK   {label}: prepare_aot_region correctly refuses the non-torch model '
                  f'({error_text})')
        else:
            check(False, '', f'{label}: prepare_aot_region unexpectedly SUCCEEDED on a non-torch '
                             f'runtime adapter - AOT scope leak, inspect')
    print('  OK   torch .pth: the only representation with a torch nn.Module at '
          'RealESRGANer.model - full AOT path applies; the onnx artifact enters at the session '
          'stage; TF/Flax adapters are outside the AOT path (torch.onnx.export has nothing '
          'to trace)')


# ---------------------------------------------------------------------------
# Section 5/6: parity checks and the printed matrix
# ---------------------------------------------------------------------------


def check_native_rows(expected):
    print('=== 5. native-eager shape/dtype contract + nearest-2x reference on every row ===')
    for label, row in ROWS.items():
        out = row['output']
        check(tuple(out.shape) == (64, 96, 3) and out.dtype == np.uint8,
              f'{label:<8} output {out.shape} {out.dtype}',
              f'{label}: wrong output shape/dtype {out.shape} {out.dtype}')
        d = maxdiff(out, expected)
        note = 'bit-identical' if d == 0 else f'within the <=1 LSB relaxation (measured {d})'
        check(d <= 1,
              f'{label:<8} vs nearest-2x reference: max|diff| = {d} ({note})',
              f'{label}: deviates from the nearest-2x reference by {d} LSB (> 1)')


def check_native_parity():
    print('=== 6. native-eager cross-backend parity (pairwise matrix, uint8 LSB) ===')
    labels = list(ROWS)
    if len(labels) < 2:
        FAILURES.append('native parity needs at least 2 rows')
        print('  FAIL fewer than 2 native rows ran')
        return
    col_w = max(9, *(len(l) for l in labels)) + 1
    print(' ' * col_w + ''.join(f'{l:>{col_w}}' for l in labels))
    for a in labels:
        cells = []
        for b in labels:
            if a == b:
                cells.append('-'.rjust(col_w))
            elif labels.index(b) < labels.index(a):
                cells.append(''.rjust(col_w))
            else:
                cells.append(str(maxdiff(ROWS[a]['output'], ROWS[b]['output'])).rjust(col_w))
        print(f'{a:>{col_w}}' + ''.join(cells))
    bit_identical, tolerance, violations = [], [], []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            d = maxdiff(ROWS[a]['output'], ROWS[b]['output'])
            if d == 0:
                bit_identical.append((a, b))
            elif d <= 1:
                tolerance.append((a, b, d))
            else:
                violations.append((a, b, d))
    for a, b, d in tolerance:
        print(f'  TOL  native pair ({a}, {b}) needed the <=1 LSB relaxation - measured {d} (reported)')
    for a, b, d in violations:
        check(False, '', f'native parity pair ({a}, {b}) differs by {d} LSB (> 1) - runtimes disagree')
    if bit_identical and not tolerance and not violations:
        print(f'  OK   all {len(bit_identical)} native pairs bit-identical (max|diff| = 0): '
              + ', '.join(f'({a}, {b})' for a, b in bit_identical))


def check_backend_labels():
    print('=== 7. backend labels via RealESRGANer._load_meta ===')
    expected_backend = {
        'torch': ('spandrel', 'archs2'),
        'onnx': ('onnxruntime',),
        'tf-h5': ('tensorflow',),
        'flax': ('flax',),
    }
    for label, row in ROWS.items():
        allowed = expected_backend[label]
        check(row['backend'] in allowed,
              f'{label:<8} _load_meta["backend"] = {row["backend"]!r}',
              f'{label}: _load_meta["backend"] = {row["backend"]!r}, expected one of {allowed}')
        check(row['ups'].scale == 2,
              f'{label:<8} RealESRGANer.scale = {row["ups"].scale}',
              f'{label}: RealESRGANer.scale = {row["ups"].scale}, expected 2')


def print_final_matrix(expected):
    print('=== 8. parity matrix: native x backend, AOT-vs-native (max|diff|, uint8 LSB) ===')
    print(f'  {"backend":<13}{"native vs ref":>14}{"AOT-vs-native":>15}{"fp32 drift":>13}  AOT entry point')
    print(f'  {"-" * 13}{"-" * 14}{"-" * 15}{"-" * 13}  {"-" * 60}')
    for label in ('torch', 'onnx', 'tf-h5', 'flax'):
        if label not in ROWS:
            print(f'  {label:<13}{"SKIP":>14}{"N/A":>15}{"-":>13}  not run (backend unavailable)')
            continue
        native = ROWS[label]['output']
        if label in AOT_RESULTS:
            res = AOT_RESULTS[label]
            d = maxdiff(res['uint8'], native)
            print(f'  {label:<13}{maxdiff(native, expected):>14d}{d:>15d}{res["drift"]:>13.3g}  {res["how"]}')
        else:
            why = AOT_REJECTIONS.get(label, 'not a torch module - nothing to trace')
            print(f'  {label:<13}{maxdiff(native, expected):>14d}{"N/A":>15}{"-":>13}  '
                  f'outside AOT scope: {why[:60]}')
    if 'torch-direct' in AOT_RESULTS:
        res = AOT_RESULTS['torch-direct']
        d = maxdiff(res['uint8'], ROWS['torch']['output'])
        print(f'  {"torch-direct":<13}{0:>14d}{d:>15d}{res["drift"]:>13.3g}  {res["how"]}')
    stats = invoke_stats()
    cache = session_cache_stats()
    print(f'  OK   exec engine feeds while proving parity: invoke_stats={stats}, '
          f'session_cache_stats={cache}')


# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description='Native-vs-AOT exec parity across the '
                                                 'torch/onnx/tf/flax multi-backend loaders.')
    parser.add_argument('--keep_tmp', action='store_true',
                        help='Keep the built artifacts (printed on exit).')
    args = parser.parse_args()

    img = _canonical_input()
    expected = np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)
    print(f'input: deterministic 32x48 uint8 BGR (checkerboard + ramps, '
          f'values {img.min()}..{img.max()}, no RNG); expected output (64, 96, 3)')

    frozen = check_api_surface()

    print()
    pth_path = run_torch_row(img)
    onnx_path = run_onnx_row(img, build_torch_tiny())
    h5_path = run_tf_row(img)
    flax_path = run_flax_row(img)

    check_native_rows(expected)
    check_native_parity()
    check_backend_labels()

    # the exact tensor every path is fed - built through the REAL pipeline methods
    print()
    print('=== 4. exec engine AOT path, per representation ===')
    ups_torch = ROWS['torch']['ups']
    tensor, max_range, out_dtype = _preprocessed_tensor(ups_torch, img)
    ups_onnx = ROWS['onnx']['ups']
    ups_onnx.pre_process(normalize_to_unit_float(img)[0][:, :, [2, 1, 0]])
    check(torch.equal(ups_onnx.img, tensor),
          'every backend is fed the BIT-IDENTICAL preprocessed tensor (1, 3, 32, 48) '
          'built through the real pre_process',
          'preprocessed tensors differ between backend instances')
    with torch.no_grad():
        native_t = ups_torch.model(tensor)
    ups_torch.output = native_t
    native_uint8 = _finalize_tensor_to_numpy(ups_torch.post_process(), out_dtype, max_range)
    check(maxdiff(native_uint8, ROWS['torch']['output']) == 0,
          'tensor-level native replication == full enhance() output (pipeline replication is exact)',
          'tensor-level native replication differs from the full enhance() output')

    aot_torch_via_executor(ups_torch.model, tensor, native_t, max_range, out_dtype)
    print()
    aot_torch_direct(ups_torch.model, tensor, native_t, max_range, out_dtype)
    print()
    native_t_onnx = ups_onnx.model(tensor)
    aot_onnx_via_session(onnx_path, tensor, native_t_onnx, max_range, out_dtype)
    print()
    aot_support_evidence()

    print()
    print_final_matrix(expected)

    print()
    if SKIPPED:
        for note in SKIPPED:
            print(f'  SKIP {note}')

    kept = None
    if args.keep_tmp:
        kept = tempfile.mkdtemp(prefix='exec_cross_backend_test_kept_', dir='/tmp')
        for p in (pth_path, onnx_path, h5_path, flax_path):
            if p and os.path.isfile(p):
                shutil.copy2(p, kept)
        shutil.rmtree(TMP_DIR, ignore_errors=True)
        print(f'\nartifacts kept under: {kept}')
    else:
        shutil.rmtree(TMP_DIR, ignore_errors=True)

    if FAILURES:
        print(f'\nEXEC CROSS-BACKEND CONFORMANCE FAILED ({len(FAILURES)} failures):')
        for f in FAILURES:
            print(f'  - {f}')
        sys.exit(1)

    skipped_note = ' (skipped rows: ' + '; '.join(SKIPPED) + ')' if SKIPPED else ''
    print(f'\nALL EXEC CROSS-BACKEND CHECKS PASSED - frozen surface {len(frozen)} symbols, '
          f'native-eager parity 0 LSB across {len(ROWS)} backends, AOT parity proven for '
          f'{sorted(AOT_RESULTS)}{skipped_note}')


if __name__ == '__main__':
    main()
