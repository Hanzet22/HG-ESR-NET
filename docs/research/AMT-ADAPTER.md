# AMT ONNX Adapter: research record (ROADMAP 15.4.3, third named family)

> Status: **RESEARCH ONLY - NOT IMPLEMENTED.** No verifiable, stably-downloadable AMT
> ONNX export was found; `AmtOnnxVFI` is therefore NOT added to realesrgan/video_vfi.py,
> `--vfi_engine` does NOT gain `amt`, and there is no conformance suite. This file is the
> research record: every candidate checked with evidence, the verified input contract
> from the official source code, a full DIY-export probe (what works, what breaks, with
> numbers), the license blocker, and the implement/skip decision with reasons.
> Research date: 2027-01-02 (sandbox: torch 2.16.0+cpu, onnx 1.24.0, onnxruntime 1.32.0;
> repo VERSION 1.5.8).

## 1. What AMT is and what it needs (the contract a future adapter must serve)

AMT = "AMT: All-Pairs Multi-Field Transforms for Efficient Frame Interpolation"
(Li et al., CVPR 2023, arXiv 2304.09790). Official code: MCG-NKU/AMT (formerly
Megvii-Research/AMT), https://github.com/MCG-NKU/AMT. Three variants: AMT-S (small),
AMT-L, AMT-G (adds a flow-guided local-search module on top of the AMT-L decoder).

Input contract, verified from the official source (not inferred):

- `Model.forward(img0, img1, embt, scale_factor=1.0, eval=False)` -
  `networks/AMT-S.py` lines 74+ (same shape for AMT-L/G):
  - `img0`/`img1`: `[B, 3, H, W]` float32, samples in [0, 1], **RGB** (the official
    demo converts cv2 BGR frames with `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)` before
    `img2tensor`), channels-first NCHW.
  - `embt`: the time embedding. The demos build it as a **rank-4 tensor** -
    `demo_2x.py`: `embt = torch.tensor(1/2).float().view(1, 1, 1, 1)`;
    `demo_8x.py`: `embt = torch.arange(1/8, 1, 1/8).float().view(1, 7, 1, 1)` and then
    feeds `embt[:, i:i+1, ...]` per synthesized frame. The decoders `embt.view(b, 1, 1, 1)`.
    A future export could also pin embt at `[B, 1]` (that is what o5-null/VFI-gui's
    adapter *infers* - see candidate 8) - the exact rank depends on the exporter, which
    is exactly why no third party has pinned it yet.
  - `embt` direction: **0.0 = img0, 1.0 = img1** - identical to this repo's `t`. The
    authoritative statement is `demo_8x.py` line 71-80: `embt = arange(1/8, 1, 1/8)`
    produces the 7 in-between frames that are concatenated `[img0, *imgt_preds, img1]`.
  - **embt is live in the graph and degenerate at the endpoints**: `_corr_scale_lookup`
    computes `t1_scale = 1. / embt` and `t0_scale = 1. / (1. - embt)`
    (`networks/AMT-S.py` lines 62-63). Feeding 0.0 or 1.0 divides by zero (torch:
    inf flow scaling; the ORT probe returned finite-but-garbage, see section 4). An
    adapter MUST short-circuit t=0/t=1 to the source frames - which the repo's adapter
    pattern already does unconditionally, but for AMT it is architecturally mandatory,
    not just contract hygiene.
  - `scale_factor` is a Python float (VRAM knob), NOT a tensor input - an export bakes
    it into the graph (at 1.0 the resize branches are never traced). A RIFE-style
    scalar `scale` runtime input is not part of this contract.
  - `eval` only changes the return dict shape; the return is a **dict**, the fused
    frame under `'imgt_pred'` (already `torch.clamp(..., 0, 1)`-ed inside the model -
    a faithful export carries the clamp as a Clip node).
- Architecture (AMT-S): RAFT-style `SmallEncoder` (instance norm) producing an
  all-pairs bidirectional correlation volume (`BidirCorrBlock`: `matmul` + `avg_pool2d`
  pyramid + `bilinear_sampler` = `F.grid_sample(align_corners=True)`), an `Encoder` +
  `InitDecoder`/`IntermediateDecoder` cascade conditioned on `embt`, a `MultiFlowDecoder`
  (3 flows) and `multi_flow_combine`. All exportable op families (opset >= 16 for
  `grid_sample`).
- Spatial requirement: the official `InputPadder(dims, divisor=16)` pads to **/16
  multiples** (`demo_2x.py` uses `padding = int(16 / scale)`, i.e. /16 at scale 1.0),
  REPLICATE mode, pad split half/half. Probe adds a stricter floor - see section 4.

## 2. Candidates checked (none yielded a downloadable export)

| # | Candidate | Verification result | Verdict |
|---|-----------|---------------------|---------|
| 1 | GitHub code search, authenticated REST API: `"amt-g.onnx" OR "amt-l.onnx" OR "amt-s.onnx" OR "amt.onnx"` (all of GitHub) | **0 results** | no AMT ONNX file is referenced anywhere on GitHub |
| 2 | GitHub repository search `amt onnx in:name` (and description queries) | **0 results** for ONNX conversion repos; all hits are research/training repos (MCG-NKU/AMT, RIFE, FILM, IFRNet, ...) or torch-only inference backends | no dedicated converter repo exists |
| 3 | PINTO0309/PINTO_model_zoo (the "item 200+" hypothesis) | Full README downloaded (310,709 bytes) and grepped: **no AMT entry exists at all** (case-insensitive `amt` -> zero matches). Among VFI models only `255_FILM` exists; RIFE is absent too | REJECTED - no entry to even evaluate |
| 4 | ailia-ai/ailia-models `frame_interpolation/` | Directory listing has no AMT model (FILM is there - that is the FILM adapter's source) | REJECTED |
| 5 | HuggingFace `lalala125/AMT` (the mirror the official README links for AMT-S/L/G weights) | Files: `amt-s.pth` 12,038,359 B, `amt-l.pth` 51,816,419 B (HTTP 200 verified), `amt-g.pth` 122,649,595 B (HTTP 200 verified), `gopro_amt-s.pth` 12,038,295 B - **all PyTorch `.pth`, no ONNX**; repo license tag `cc-by-nc-sa-4.0` | REJECTED as an ONNX source; USED as the DIY-export weight source (section 4) |
| 6 | HuggingFace spaces `NKU-AMT/AMT` (official demo space) and `measior/AMT` | File trees are the torch `networks/` code + demo scripts - **no .onnx anywhere** | evidence only |
| 7 | Comfy-Org/Frame-Interpolation + Fannovel16/ComfyUI-Frame-Interpolation | Comfy-Org hosts film/rife `.safetensors` only; the Fannovel16 "Add AMT" release ships a torch ckpt (`anime_interp_full.ckpt`) loaded by torch in ComfyUI | REJECTED - not ONNX |
| 8 | o5-null/VFI-gui (the most complete third-party ONNX-VFI effort; source of the FILM adapter's lead) | torch backend loads AMT-S/L/G `.pth` from `lalala125`; its ONNX backend is **RIFE-only**; `core/backends/adapters/amt.py` exists but its docstring states verbatim: "``models/`` 目录中**没有 AMT 的 ONNX 资产**，输入名与 embt 具体形状为推断值（契约待导出确认）" - "there is NO AMT ONNX asset in models/, input names and embt shape are inferred values (contract pending export confirmation)" | decisive negative evidence: even the active third-party integrator has no export and marks its adapter contract as unconfirmed |
| 9 | ModelScope (`amt`) | Only automatic-music-transcription models ("AMT" the task) | REJECTED |
| 10 | MCG-NKU/AMT itself | `list_releases` -> **no GitHub releases exist** (weights are Google Drive / Baidu / HF-mirror `.pth`); no conversion script in the repo; issue tracker has no ONNX thread | no official export, no official intent |
| 11 | GitHub code searches `"AMT" "embt"/"emb_t"/"frame0" + onnx`, `"AMT-S" "onnx"`, `"amt" "imgt_pred" "onnx"` | Only torch backends and one other repo's IFRNet (not AMT) export script; VFI-gui hits as in candidate 8 | confirms 1-10 |
| 12 | HF full-text/model/space search for AMT+ONNX; English and Chinese web searches for AMT ONNX conversions (openvino/ncnn/tensorrt) | Nothing relevant; all "AMT" hits are music transcription, text models, or non-ONNX VFI weights | confirms 1-11 |

**Conclusion: as of 2027-01-02 there is NO verifiable, stably-downloadable AMT ONNX
export anywhere.** Every downloadable AMT artifact is a PyTorch checkpoint, and the
only stable download source for the weights themselves is the HuggingFace mirror
(`https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth`, HTTP 200, 12,038,359 B,
sha256 `07e7e03405c213fe4405678db9b42d05671e48c56faf6a441b99bb0047d3cf77`, checkpoint
dict with keys `epoch` (= 295) and `state_dict` (213 tensors)).

## 3. DIY export probe (what a future implementer gets)

Since no third-party export exists, the probe asked: **does exporting AMT-S to ONNX
ourselves even work?** The answer: mechanically yes, with two hard, probe-derived
constraints. Artifacts were kept in /tmp (nothing is shipped; nothing below is a
"stable URL" - it is a recipe).

Verified recipe (ran end-to-end in this sandbox):

1. `git clone --depth 1 https://github.com/MCG-NKU/AMT` (CC BY-NC code).
2. Download `amt-s.pth` from the HF mirror (section 2, candidate 5).
3. Load the model: the official file is `networks/AMT-S.py` - a **dash filename that
   normal imports cannot load**; the official demos go through
   `importlib.import_module('networks.AMT-S')`. A loader needs
   `importlib.util.spec_from_file_location(...)` with the repo root on `sys.path`.
4. `model = Model()` (AMT-S defaults need no config file);
   `model.load_state_dict(ckpt['state_dict'], strict=True)`;
   `model.eval()`.
5. Wrap the dict-returning forward into a tensor-returning module:
   `return self.m(img0, img1, embt)['imgt_pred']`.
6. `torch.onnx.export(wrapper, (img0, img1, embt), out.onnx, input_names=['img0','img1','embt'],
   output_names=['output'], dynamic_axes={'img0': {0:'batch',2:'height',3:'width'},
   'img1': {...}}, opset_version=17, dynamo=False)` with the probe tensors at a
   **128x192** input size (why 128 - see below).

Resulting graph (parsed with `onnx.load(..., load_external_data=False)`):

- producer `pytorch 2.16.0`, opset `('', 17)`, ir_version 8, **2,677 nodes**,
  12,304,405 bytes
- inputs: `img0` float32 `[batch, 3, height, width]`, `img1` float32 `[batch, 3,
  height, width]`, `embt` float32 `[1, 1, 1, 1]` (rank-4, as traced from the official
  demo convention)
- output: `output` float32, dynamic dims, Clamp of the fused `imgt_pred`

Export-watcher warnings, recorded honestly: `instance_norm` exported with
train-mode warning (numerics still matched torch - see parity below); a
`torch.tensor(dim)` TracerWarning inside `BidirCorrBlock.corr` (constant-folded, harmless);
an `assert coords0.shape == coords1.shape` traced as a constant (fine for a two-frame model).

**Parity (ORT CPUExecutionProvider vs torch eval, same weights):** at the traced
size 128x192, t=0.5: max abs diff **8.2e-6**. Cross-size faithfulness of the dynamic
export: 128x128 max diff 0.0; 192x192 max diff 2.0e-4; 192x320 max diff 1.2e-3.
So the naive TorchScript-traced dynamic export IS size-faithful for every probed size
at or above the floor in section 4 (the `h // 8`-style constants trace to shape ops
that generalize).

**Other probe results (on the exported graph unless noted):**

- Determinism: two identical ORT runs -> `np.array_equal` True.
- Output range: exactly [0, 1] (the model's own clamp is baked in as Clip). Defensive
  clipping in an adapter stays cheap and harmless.
- embt liveness: outputs differ across t (max pixel delta 1.0 on the moving-square
  pair between t=0.0 and t=0.5), i.e. embt is NOT constant-folded away.
- MAE drift on a moving-square pair (128x192, 144 px single-step displacement):
  MAE-to-img0 rises with t (0.0139 -> 0.0150 -> 0.0158) and MAE-to-img1 also rises
  (0.0112 -> 0.0127 -> 0.0132), and the square's center-of-mass across
  t = 0.25/0.5/0.75 is non-monotone (102.7, 94.7, 96.3). Same honest reading as the
  FILM research doc: a single-step 144 px jump is outside what one-shot synthesis
  tracks monotonically; trajectory quality is the model's own and belongs to the
  15.9 benchmark, not to a contract check. Near-identical natural frames made the
  MAE table flat/inconclusive (the FILM doc hit the same probe pitfall) - the
  moving-square table is the informative one and even it is noisy at the extremes;
  the authoritative direction statement is the official `demo_8x.py` code (section 1).
- t = 0.0 / 1.0 through ORT: no NaN produced, but semantically degenerate
  (1/embt division in `_corr_scale_lookup`; torch produces inf there). Endpoints
  must be short-circuited, never fed to the network.

**Constraint A - /16 multiples are hard-required.** Non-tiled sizes crash inside
`_corr_scale_lookup`: at 96x104, torch raises
`RuntimeError: The size of tensor a (13) must match the size of tensor b (14) at
non-singleton dimension 3` (coord grid `96//8=12, 104//8=13` vs feature maps). This
is why the official InputPadder exists (divisor 16).

**Constraint B - both sides must be >= 128 (the load-bearing probe).** With /16
multiples enforced, the model still degenerates on small inputs - torch output is
**all-NaN** for every probed square below 128 (96x96, 112x112) AND for every probed
non-square with any side below 128 (96x128, 128x96, 96x160, 112x144, 112x128, 96x176);
everything at 128 and above ran clean (128x128, 128x192, 144x144, 160x160, 192x192,
192x320, 512x512, 720x1280, natural and random data alike). Notably, ORT does NOT
reproduce the torch NaN below the floor - it returns finite-but-unvalidated values -
so the floor MUST be enforced by padding, never by trusting the runtime to fail
loudly. Derived rule for a future `AmtOnnxVFI`: pad each side up to
`max(128, ceil(side / 16) * 16)` (REPLICATE / numpy `edge`, matching the official
InputPadder), then crop back. This is probe-derived, not a proven minimal rule -
the 96/112 NaNs were not root-caused (likely the correlation pyramid + decoder at
H/16 with instance norm on tiny maps), and the boundary is only verified for AMT-S
epoch 295.

## 4. License: the non-commercial blocker

- Official AMT code **and weights**: LICENSE file verified at the repo root -
  "Attribution-NonCommercial 4.0 International" (**CC BY-NC 4.0**); README License
  section: "for non-commercial use only".
- The HuggingFace mirror additionally tags `cc-by-nc-sa-4.0` (which would add
  ShareAlike on top of NC for that mirror's packaging; the authoritative upstream
  statement is the repo's CC BY-NC 4.0).
- Any ONNX export derived from these weights inherits the NC status of the
  checkpoint.

This is materially different from the two shipped adapters: RIFE v4.17-lite is MIT,
FILM is Apache-2.0 (both recorded in docs/research/FILM-ADAPTER.md and the RIFE
conformance suite). The repo's neural-adapter pattern ships *no weights* and points
`--vfi_model` at exports the user trusts - but its help text, research docs, and test
suites all steer toward permissively licensed artifacts. Making AMT the third
recommended family would steer users to non-commercial-only weights as the default
acquisition path, which is a project-policy decision, not a patch-task decision.

## 5. Decision: SKIP implementation (with reasons)

Per the task's own gate ("IF a verified export exists ... otherwise DELIVER the
research doc only"), `AmtOnnxVFI` was **not** implemented:

1. **No stable URL to wire.** The RIFE/FILM adapter pattern is "point --vfi_model at
   a verified third-party export; URLs download+cache like --model_url". For AMT
   there is nothing to point at (section 2). A CLI path whose only acquisition story
   is "run a 30-line export script yourself against NC weights" is a different, much
   weaker contract than the two shipped adapters - and one that cannot be verified
   end-to-end from here, since nothing can be published (no commit/push in this
   workflow) and /tmp artifacts are ephemeral.
2. **License policy.** CC BY-NC 4.0 weights (section 4) make any default-recommended
   AMT artifact non-commercial. That decision belongs to the project owner, taken
   with the NC implications in view - not to this patch.
3. **A conformance suite would be plumbing, not conformance.** The RIFE/FILM suites
   validate against real downloadable weights (motion sanity, CLI end-to-end). Without
   a stable export, `test_video_vfi_amt.py` could only exercise a test-time DIY export
   of a randomly acquired checkpoint - it would never test the thing users would
   actually run, unlike its two siblings.
4. **The roadmap already lists AMT as future work** (ROADMAP section 15.4.3);
   this record keeps that status honest and makes the follow-up cheap.

What a future implementation needs (decision already made, evidence above):

- a verified third-party export appearing (re-run section 2's search first), OR a
  project-owner decision to accept the NC license and ship the DIY recipe as the
  documented acquisition path;
- signature contract: two rank-4 NCHW inputs (channels-first, static dim 3 at index 1)
  plus a scalar/rank<=2 time input named `embt` or similar (accept rank-4 `[1,1,1,1]`
  AND rank<=2 `[B,1]` - the rank is exporter-dependent; VFI-gui infers `[B, 1]`,
  the official convention is `[1,1,1,1]`); reject single-input SR exports and
  NHWC FILM-style exports with specific diagnoses, mirroring `RifeOnnxVFI`/`FilmOnnxVFI`;
- padding: `max(128, ceil(side / 16) * 16)` per side, REPLICATE (`numpy edge`) mode,
  crop back (section 4, constraint B; stricter than the official /16 alone);
- BGR -> RGB around the session (repo cv2 convention vs RGB training data);
  output clip to [0, 1] then `rint` back to the input dtype;
- t=0/t=1 short-circuit mandatory (endpoint degeneracy, section 1);
- if exporting ourselves: the section 3 recipe (opset >= 16 for grid_sample; 17
  verified), parity-check every size class the adapter feeds, and re-probe AMT-L/G
  separately (AMT-G's local-search module was NOT probed here - same recipe is
  plausible but unverified).

## 6. Honest gaps

- **Single-point-in-time research.** This record reflects 2027-01-02. A third-party
  export (PINTO item, HF conversion, ailia addition) may appear later; the section 2
  search takes minutes to re-run.
- **AMT-S only.** The probe covers AMT-S (epoch 295, Vimeo90K-trained, the repo's
  demo default). AMT-L/AMT-G/gopro_amt-s weights were only HEAD-verified as
  downloadable (51.8 MB / 122.6 MB); their exports and size behavior were not probed.
- **NaN floor root cause unknown.** The sub-128 all-NaN degeneracy (torch) and the
  ORT finite-garbage divergence below the floor are empirical boundaries, not
  explained mechanisms; the padding rule is derived, not proven minimal.
- **No quality claim, no benchmark.** Nothing here measures interpolation quality -
  that stays the 15.9 benchmark's job, as for every other engine.
- **The DIY export is not a deliverable.** It lives in /tmp with no distribution
  channel; anyone re-deriving it gets bit-identical graph logic only in the sense of
  the recorded recipe (torch version differences will change node counts).
