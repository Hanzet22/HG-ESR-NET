"""Standalone batch runner for the multi-model Google Colab upscale workflow.

Drives inference_realesrgan.py as a subprocess, one model at a time, over a
per-model folder layout:

    <inputs-root>/<ModelName>/<input>.png  ->  <outputs-root>/<ModelName>/<input>_out.<ext>

This is the committed, reproducible replacement for the uncommitted Colab
driver (the one with the '[RESUME] Staged missing inputs' / 'DRIVE OUTPUTS
DETECTED' / '[MONITOR]' strings): the same workflow, but every decision is
printed, every spawned command is recorded, and every run leaves a JSON
record behind - so a batch can be interrupted (Colab disconnect, Ctrl+C, OOM
kill) and resumed by re-running the exact same command.

Resume counting (ROADMAP 16.5 - "Do not infer full completion from the number
of files that happen to exist"): for every input image the runner looks for a
matching output BY STEM (<stem>_out.<any extension>) in the model's output
folder and counts the input as processed only when that file exists and is
non-empty. Stray files, comparison sidecars and zero-byte/partial files never
inflate the count. Only the unprocessed inputs are staged (os.link first,
shutil.copy2 when input and staging sit on different filesystems - the normal
Colab case: Drive vs local disk) into <work-dir>/staged/<ModelName>/, so the
child process sees exactly the files that still need work and can never
overwrite a finished output (ROADMAP 16.5 overwrite policy).

Each model gets a run record at <work-dir>/run-records/<ModelName>.json
(model, url, command, started/finished, return code, inputs expected, outputs
before/after, status) - the batch-granularity form of the per-input processing
record required by ROADMAP 16.5. Failures are classified into one line
(checkpoint format / URL 404 / OOM / interrupt / generic) per ROADMAP 16.4.

Stdlib only; torch/cv2 stay inside the child process. The child's stdout is
inherited (streams straight through) and its stderr is piped, echoed live, and
kept in a tail buffer for failure classification. --check-urls sends HEAD
requests only (timeout 30, redirects followed, body never fetched).

Colab usage:

    !git clone https://github.com/Hanzet22/HG-ESR-NET && cd HG-ESR-NET
    !python3 scripts/colab_batch_runner.py \
        --inputs-root /content/drive/MyDrive/upscale/inputs \
        --outputs-root /content/drive/MyDrive/upscale/outputs \
        --work-dir /content/upscale_work \
        --tile 256 --models all

Re-running the same command resumes: complete models print 'remaining 0' and
cost nothing, partial models only run their missing inputs.
"""

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INFERENCE_SCRIPT = os.path.join(REPO_ROOT, 'inference_realesrgan.py')
VERIFIED_URLS_DOC = os.path.join(REPO_ROOT, 'docs', 'VERIFIED-MODEL-URLS.md')

# Keep in sync with inference_realesrgan.py's --suffix default ('out').
OUTPUT_SUFFIX = 'out'

# Extensions this runner treats as image inputs (the child re-checks decodability).
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.jpe', '.jfif', '.webp', '.bmp', '.tif', '.tiff', '.tga'}

_HEAD_UA = 'Mozilla/5.0 (compatible; HG-ESR-NET colab batch runner)'

# Model manifest: name -> {url, scale, notes}. The name must match the
# inputs-root/<ModelName>/ and outputs-root/<ModelName>/ folder names.
#
# 'url' is the checkpoint source handed to inference_realesrgan.py --dfl (the
# realesrgan.model_url resolver downloads and caches it under weights/from_url/).
# url=None means there is no fetchable URL for the image batch - the model is
# skipped with a clear line instead of guessed at. A 'HF:'-prefixed url is a
# PLACEHOLDER: it gets filled from docs/VERIFIED-MODEL-URLS.md when that doc
# exists (see load_verified_urls), otherwise the model is skipped the same way.
# 'scale' is the -s default for the model (overridden by --outscale).
MODELS = {
    '4x-UltraSharpV2': {
        'url':
        'https://huggingface.co/Kim2091/UltraSharpV2/resolve/main/4x-UltraSharpV2.pth',
        'scale':
        4,
        'notes':
        'Verified HuggingFace resolve URL (Kim2091/UltraSharpV2, DAT2; GitHub release has '
        'no assets - Ko-fi distribution; a safetensors twin and ONNX also live there)',
    },
    '2x-Ani4VK-v2-Compact': {
        'url': 'https://github.com/Sirosky/Upscale-Hub/releases/download/Ani4K-v2/2x_Ani4Kv2_G6i2_Compact_107500.pth',
        'scale': 2,
        'notes': 'Verified direct GitHub release asset (Sirosky/Upscale-Hub, tag Ani4K-v2)',
    },
    '2x-GameUpV2-TSCUNet-Small': {
        'url':
        None,
        'scale':
        2,
        'video_only':
        True,
        'notes':
        'VIDEO-ONLY model (15-ch = 5-frame input); excluded from image batches; '
        'use https://github.com/Kim2091/SCUNet',
    },
    '4x-PBRify-UpscalerV4': {
        'url':
        'https://github.com/Kim2091/Kim2091-Models/releases/download/4x-PBRify_UpscalerV4/4x-PBRify_UpscalerV4.pth',
        'scale': 4,
        'notes': 'Verified direct GitHub release asset (Kim2091/Kim2091-Models, tag 4x-PBRify_UpscalerV4)',
    },
}


def _is_placeholder(url):
    """True when a manifest URL is not directly fetchable and must be filled in
    (docs/VERIFIED-MODEL-URLS.md) or worked around with --model-path first."""
    return not url or url.startswith('HF:')


def load_verified_urls():
    """Fold docs/VERIFIED-MODEL-URLS.md rows into the MODELS manifest (when the doc exists).

    The doc's table is laid out as (URLs wrapped in backticks in the markdown):

        | Model | Verified URL | Format | Arch | Scale | License / Source note |

    Header/separator rows carry no http URL, so they are skipped naturally;
    scale cells read like '2x'/'4x'. A row whose name matches an existing
    manifest entry fills that entry's URL if the manifest URL is still a
    placeholder; any other row is added as an extra manifest entry, so the
    doc stays the single place where newly verified models appear. A missing
    doc is normal - the seeded manifest already carries the verified URLs.
    Returns the number of rows applied.
    """
    if not os.path.isfile(VERIFIED_URLS_DOC):
        return 0
    applied = 0
    with open(VERIFIED_URLS_DOC, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('|'):
                continue
            cells = [c.strip().strip('`') for c in line.strip('|').split('|')]
            if len(cells) < 2 or not cells[1].startswith('http'):
                continue
            name, url = cells[0], cells[1]
            # scale sits in the Scale column ('2x'/'4x'/'1x'); fall back to a
            # bare-digit third cell in case the doc ever moves columns around
            scale = None
            for idx in (4, 2):
                if len(cells) > idx and cells[idx].rstrip('xX').isdigit():
                    scale = int(cells[idx].rstrip('xX'))
                    break
            notes = 'URL verified in docs/VERIFIED-MODEL-URLS.md'
            if len(cells) > 5 and cells[5]:
                notes += f' - {cells[5]}'
            existing = MODELS.get(name)
            if existing is not None and _is_placeholder(existing.get('url')):
                existing['url'] = url
                if scale:
                    existing['scale'] = scale
                applied += 1
            elif existing is None:
                MODELS[name] = {'url': url, 'scale': scale, 'notes': notes}
                applied += 1
    return applied


def list_inputs(model_dir):
    """Sorted image files directly inside `model_dir` (non-recursive, like the
    child's glob). Unrecognized extensions are ignored - the child would skip
    them as undecodable anyway."""
    entries = []
    for name in sorted(os.listdir(model_dir)):
        path = os.path.join(model_dir, name)
        if os.path.isfile(path) and os.path.splitext(name)[1].lower() in IMAGE_EXTS:
            entries.append(path)
    return entries


def find_processed_stems(out_dir, suffix):
    """Stems that already have an output in `out_dir`, keyed by '<stem>_<suffix>'.

    The extension of the output is irrelevant (it may differ from the input's,
    e.g. --ext png or an RGBA input forced to png) - only the '<stem>_<suffix>.'
    shape is matched, and the trailing dot stops stem 'img1' from matching
    'img10_out.png'. Zero-byte files, subdirectories and io_safe atomic-write
    temps ('<stem>.<pid>.part-<n><ext>') never count: resume only from
    validated outputs (ROADMAP 16.5).
    """
    done = set()
    if not os.path.isdir(out_dir):
        return done
    marker = '_' + suffix + '.'
    for name in os.listdir(out_dir):
        path = os.path.join(out_dir, name)
        try:
            if not os.path.isfile(path) or os.path.getsize(path) <= 0 or '.part-' in name:
                continue
        except OSError:
            continue
        if marker in name:
            done.add(name.split(marker, 1)[0])
    return done


def stage_pending(pending, staged_dir):
    """Populate `staged_dir` with ONLY the inputs that still need work.

    A previous run's staging content is wiped first: this is the script's own
    scratch space, and a stale copy could make the child see an input that
    resume counting already considers done. Hardlinking is tried first (free,
    instant, zero extra disk when inputs and staging share a filesystem);
    shutil.copy2 takes over on OSError - the normal case on Colab, where the
    inputs sit on Drive (a different filesystem from the local disk).
    """
    if os.path.isdir(staged_dir):
        shutil.rmtree(staged_dir)
    os.makedirs(staged_dir)
    staged = []
    for src in pending:
        dst = os.path.join(staged_dir, os.path.basename(src))
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
        staged.append(dst)
    return staged


def build_command(staged_dir, out_dir, tile, outscale, ext, source_flag, source_value):
    """Exact argv handed to inference_realesrgan.py.

    --fp32 and --log_level info are fixed (the maintainer's Colab baseline);
    -t/-s/--ext come from this script's flags; the checkpoint arrives through
    --dfl <url> (downloaded and cached by realesrgan.model_url) or, when
    --model-path is given, through --model_path <file> instead.
    """
    return [
        sys.executable,
        '-u',
        INFERENCE_SCRIPT,
        '-i',
        staged_dir,
        '-o',
        out_dir,
        '-t',
        str(tile),
        '-s',
        str(outscale),
        '--fp32',
        '--log_level',
        'info',
        '--ext',
        ext,
        source_flag,
        source_value,
    ]


def check_url(url, timeout=30):
    """HEAD-only reachability probe for a model URL.

    Uses a Request with method='HEAD' (so the model body is never fetched),
    timeout=30, and urllib's default redirect following (GitHub release
    assets answer 302 onto their CDN; the final status is reported). Returns
    'OK HTTP <status>[ -> <final host/path>]' or 'FAIL ...' - the caller only
    needs to know whether it starts with 'OK'.
    """
    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': _HEAD_UA})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 - https URL from the trusted manifest
            status = getattr(resp, 'status', None) or getattr(resp, 'code', 0)
            final = resp.geturl()
            extra = ''
            if final != url:
                # Show only scheme+host+path of the redirect target: release-asset
                # CDNs append kilobytes of signed-URL query parameters.
                parts = urllib.parse.urlsplit(final)
                extra = ' -> ' + urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, '', ''))
            return f'OK HTTP {status}{extra}'
    except urllib.error.HTTPError as e:
        reason = ' (host rejects HEAD?)' if e.code in (403, 405) else ''
        return f'FAIL HTTP {e.code} {e.reason}{reason}'
    except (urllib.error.URLError, OSError) as e:
        return f'FAIL {e}'


def classify_failure(return_code, stderr_tail):
    """One-line reason for a failed child run.

    ROADMAP 16.4 requires OOM, external termination, invalid checkpoints and
    ordinary errors to stay distinguishable; this maps the observed exit code
    plus the tail of the child's stderr onto that vocabulary. 'invalid load
    key' should no longer occur (model_url sniffs the checkpoint extension
    from the file's magic bytes), but the mapping is kept as a regression
    guard. Exit codes are Python-style (negative = killed by that signal;
    137 is the shell's rendering of SIGKILL).
    """
    text = '\n'.join(stderr_tail).lower()
    if 'invalid load key' in text or 'unpickling error' in text:
        return 'checkpoint format issue - the loader could not read the file'
    if '404' in text:
        return 'URL 404 - asset renamed?'
    if return_code in (137, -9) or 'out of memory' in text or 'bad_alloc' in text:
        # 137/-9 is evidence of external termination (host OOM-killer or a
        # manual kill), NOT proof that Python caught a recoverable OOM - but
        # the remedy on Colab is the same either way: shrink --tile.
        return 'OOM - reduce --tile'
    if return_code in (130, -2) or 'keyboardinterrupt' in text:
        return 'interrupted by user (Ctrl+C)'
    tail = next((line for line in reversed(stderr_tail) if line.strip()), '')
    return f'exit code {return_code}' + (f' - {tail.strip()[:200]}' if tail else '')


def write_run_record(records_dir, record):
    """Write one JSON run record atomically (tmp file + os.replace, same
    spirit as realesrgan.io_safe.save_image_atomic but for a tiny dict)."""
    os.makedirs(records_dir, exist_ok=True)
    path = os.path.join(records_dir, record['model'] + '.json')
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(record, f, indent=2)
        f.write('\n')
    os.replace(tmp, path)
    return path


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def run_model(index, total, name, spec, args, staged_root, records_dir):
    """Plan, stage, run and record one model. Returns its final status string."""
    prefix = f'[{index}/{total}]'
    notes = spec.get('notes', '')
    record = {
        'model': name,
        'url': spec.get('url'),
        'command': None,
        'started': _now(),
        'finished': None,
        'return_code': None,
        'inputs_expected': 0,
        'outputs_before': 0,
        'outputs_after': 0,
        'status': None,
    }

    def finish(status, outputs_after=None, return_code=None):
        record['status'] = status
        record['finished'] = _now()
        if return_code is not None:
            record['return_code'] = return_code
        if outputs_after is not None:
            record['outputs_after'] = outputs_after
        if not args.dry_run:
            path = write_run_record(records_dir, record)
            print(f'{prefix} {name} — record: {path}')
        return status

    in_dir = os.path.join(args.inputs_root, name)
    out_dir = os.path.join(args.outputs_root, name)

    if not os.path.isdir(in_dir):
        print(f'{prefix} {name} — SKIPPED: no input folder {in_dir} (layout is inputs-root/<ModelName>/)')
        return finish('missing-inputs')

    inputs = list_inputs(in_dir)
    record['inputs_expected'] = len(inputs)
    if not inputs:
        print(f'{prefix} {name} — SKIPPED: no image inputs in {in_dir}')
        return finish('no-inputs')

    # Resume counting: reconcile BY STEM against matching outputs, never by
    # raw file count (ROADMAP 16.5).
    processed = find_processed_stems(out_dir, OUTPUT_SUFFIX)
    stems = [os.path.splitext(os.path.basename(p))[0] for p in inputs]
    if len(set(stems)) != len(stems):
        print(f'{prefix} {name} — WARNING: duplicate input stems (same name, different extension) '
              'share one output slot - counting may under-report work for them')
    outputs_before = sum(1 for s in stems if s in processed)
    pending = [p for p, s in zip(inputs, stems) if s not in processed]
    record['outputs_before'] = outputs_before
    print(f'{prefix} {name} — outputs {outputs_before}/{len(inputs)} — remaining {len(pending)}')

    # Checkpoint source. A manual --model-path wins over the manifest (that is
    # how a placeholder / manual-distribution model is run), except for
    # video-only models, which never belong in the image batch no matter what.
    if args.model_path is not None and not spec.get('video_only'):
        source_flag, source_value = '--model_path', args.model_path
    elif spec.get('video_only') or spec.get('url') is None:
        print(f'{prefix} {name} — SKIPPED: manual checkpoint missing (or video-only) — {notes}')
        return finish('skipped-manual-checkpoint-missing', outputs_after=outputs_before)
    elif _is_placeholder(spec.get('url')):
        print(f'{prefix} {name} — SKIPPED: URL is the placeholder {spec["url"]} — fill it in MODELS '
              f'(or docs/VERIFIED-MODEL-URLS.md) or pass --model-path — {notes}')
        return finish('skipped-placeholder-url', outputs_after=outputs_before)
    else:
        source_flag, source_value = '--dfl', spec['url']

    if not pending:
        print(f'{prefix} {name} — already complete, nothing to do')
        return finish('already-complete', outputs_after=outputs_before)

    # Optional preflight (ROADMAP 16.4): HEAD probe before spawning, never a
    # body download - a dead link fails here instead of after a wasted staging.
    if args.check_urls:
        result = check_url(source_value)
        print(f'{prefix} {name} — URL check: {result}')
        if not result.startswith('OK'):
            print(f'{prefix} {name} — SKIPPED: URL preflight failed')
            return finish('skipped-url-check-failed', outputs_after=outputs_before)

    staged_dir = os.path.join(staged_root, name)
    if args.dry_run:
        print(f'{prefix} {name} — [DRY RUN] would stage {len(pending)} file(s) into {staged_dir} '
              '(hardlink first, copy fallback across filesystems)')
    else:
        staged = stage_pending(pending, staged_dir)
        print(f'{prefix} {name} — staged {len(staged)} file(s) into {staged_dir}')

    outscale = args.outscale if args.outscale is not None else (spec.get('scale') or 4)
    cmd = build_command(staged_dir, out_dir, args.tile, outscale, args.ext, source_flag, source_value)
    cmd_str = shlex.join(cmd)
    record['command'] = cmd_str
    print(f'{prefix} {name} — command: {cmd_str}')
    if args.dry_run:
        return finish('dry-run')

    os.makedirs(out_dir, exist_ok=True)
    t0 = time.monotonic()
    stderr_tail = deque(maxlen=40)
    proc = None
    try:
        # stdout is inherited so the child's progress prints straight through;
        # stderr is piped so it can be echoed live AND kept for classification.
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stderr=subprocess.PIPE, text=True, bufsize=1)
        for line in proc.stderr:
            stderr_tail.append(line.rstrip('\n'))
            print(line, end='', file=sys.stderr)
        return_code = proc.wait()
    except KeyboardInterrupt:
        print(f'{prefix} {name} — interrupted (Ctrl+C) — terminating the child process')
        if proc is not None:
            try:
                proc.terminate()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        # Recount what actually landed before the interrupt: the atomic writer
        # never publishes partial files, so only complete outputs are counted.
        outputs_after = sum(1 for s in stems if s in find_processed_stems(out_dir, OUTPUT_SUFFIX))
        return finish(
            'interrupted', outputs_after=outputs_after, return_code=proc.returncode if proc is not None else None)

    elapsed = time.monotonic() - t0
    outputs_after = sum(1 for s in stems if s in find_processed_stems(out_dir, OUTPUT_SUFFIX))
    record['outputs_after'] = outputs_after
    record['return_code'] = return_code
    unresolved = len(inputs) - outputs_after
    if return_code == 0 and unresolved == 0:
        print(f'{prefix} {name} — done in {elapsed:0.1f}s — outputs {outputs_after}/{len(inputs)}')
        return finish('completed')
    if return_code == 0:
        # The child exited 0 but some inputs produced no validated output
        # (unreadable files or per-image failures it caught) - say so instead
        # of letting a partial result set pass as complete (ROADMAP 16.5).
        print(f'{prefix} {name} — PARTIAL in {elapsed:0.1f}s — outputs {outputs_after}/{len(inputs)} — '
              f'UNRESOLVED inputs: {unresolved} (see the child log above)')
        return finish('partial', return_code=return_code)
    reason = classify_failure(return_code, list(stderr_tail))
    print(f'{prefix} {name} — FAILED after {elapsed:0.1f}s — {reason} (exit code {return_code})')
    return finish('failed', return_code=return_code)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--inputs-root',
        type=str,
        default='inputs',
        help='Folder holding one sub-folder per model (Colab: /content/drive/MyDrive/.../inputs)')
    parser.add_argument('--outputs-root', type=str, default='outputs', help='Folder receiving one sub-folder per model')
    parser.add_argument(
        '--work-dir',
        type=str,
        default='colab-batch-work',
        help='Scratch dir for per-model staging copies and JSON run records')
    parser.add_argument(
        '--models',
        type=str,
        default='all',
        help='Comma-separated model names or "all"; names must match the MODELS manifest '
        'and the inputs-root sub-folder names')
    parser.add_argument(
        '--tile',
        type=int,
        default=0,
        help='Tile size forwarded to inference_realesrgan.py -t (0 = no tiling; reduce it on CUDA OOM)')
    parser.add_argument(
        '--outscale',
        type=float,
        default=None,
        help='Final upscale factor forwarded as -s; default: each model\'s manifest scale hint '
        '(4 when it has none)')
    parser.add_argument(
        '--ext', type=str, default='auto', help='Output image extension forwarded as --ext (auto | png | jpg | ...)')
    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='Use ONE manually downloaded checkpoint file for every selected model '
        '(passed as --model_path instead of --dfl; intended with --models <one name> '
        'for checkpoints distributed outside a fetchable URL). Video-only models stay excluded.')
    parser.add_argument(
        '--check-urls',
        action='store_true',
        help='HEAD-probe each model URL before spawning (redirects followed, body never '
        'downloaded) and skip models whose URL fails')
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Print the resume plan and the exact commands without staging, spawning or '
        'writing records (--check-urls still performs its read-only HEAD probes)')
    args = parser.parse_args()

    if not os.path.isfile(INFERENCE_SCRIPT):
        raise SystemExit(f'inference_realesrgan.py not found next to this script (expected {INFERENCE_SCRIPT})')
    if not os.path.isdir(args.inputs_root):
        raise SystemExit(f'--inputs-root does not exist: {args.inputs_root}')
    if args.model_path is not None and not os.path.isfile(args.model_path):
        raise SystemExit(f'--model-path does not exist: {args.model_path}')

    applied = load_verified_urls()
    if applied:
        print(f'[MANIFEST] applied {applied} verified URL row(s) from {VERIFIED_URLS_DOC}')

    if args.models.strip().lower() == 'all':
        selected = list(MODELS)
    else:
        selected = [m.strip() for m in args.models.split(',') if m.strip()]
        unknown = [m for m in selected if m not in MODELS]
        if unknown:
            raise SystemExit('Unknown model name(s): ' + ', '.join(unknown) + '\nKnown names: ' + ', '.join(MODELS))

    staged_root = os.path.join(args.work_dir, 'staged')
    records_dir = os.path.join(args.work_dir, 'run-records')
    mode = ' [DRY RUN - no staging, no runs, no records]' if args.dry_run else ''
    print(f'[BATCH] models: {len(selected)} | inputs-root: {args.inputs_root} | '
          f'outputs-root: {args.outputs_root} | work-dir: {args.work_dir}{mode}')

    results = []
    interrupted = False
    for index, name in enumerate(selected, 1):
        try:
            status = run_model(index, len(selected), name, MODELS[name], args, staged_root, records_dir)
        except KeyboardInterrupt:
            print('[BATCH] interrupted between models — finished models are already recorded; '
                  're-run the same command to resume')
            interrupted = True
            break
        results.append((name, status))
        if status == 'interrupted':
            print('[BATCH] interrupted run recorded — re-run the same command to resume')
            interrupted = True
            break

    print('[SUMMARY]')
    for name, status in results:
        print(f'  {name}: {status}')
    completed = sum(1 for _, s in results if s == 'completed')
    failed = sum(1 for _, s in results if s in ('failed', 'partial'))
    skipped = len(results) - completed - failed
    print(f'[SUMMARY] completed {completed}, failed {failed}, skipped/other {skipped}' +
          (' — batch interrupted' if interrupted else ''))
    return 1 if (failed or interrupted) else 0


if __name__ == '__main__':
    sys.exit(main())
