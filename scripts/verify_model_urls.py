"""Preflight checker for model-URL manifests (ROADMAP 17.3, 'download and validation steps').

Validates every model URL in a manifest WITHOUT downloading any checkpoint body:
one HEAD request per URL (urllib follows redirects by default; the final status,
the effective URL after redirects and the Content-Length when present are
reported). Hosts that reject HEAD - HuggingFace's CDN answers 405/429 to probes,
GitHub sometimes 403s them - get a ranged GET (Range: bytes=0-15) as the
fallback probe; a 429/405 HEAD with a successful ranged GET still counts as OK
(the fallback is noted on the line). Even when a host ignores the Range header
the response is closed right after the 16-byte read, so no URL ever downloads
more than 16 bytes. Requests are 0.5 s apart to stay polite.

--sniff runs the fetched 16-byte header through the same magic-byte tests as
realesrgan.universal_loader.detect_checkpoint_format (looks_like_onnx_header for
the ONNX protobuf tag, the 8-byte-length + '{' shape for safetensors, everything
else torch) and prints the predicted format ('.onnx' / '.safetensors' / '.pth')
per URL, warning - but never failing - when the prediction disagrees with the
extension embedded in the URL or with the manifest's Format column.

Sources (default: --auto):
    --file PATH   one URL per line, optionally 'Name|URL'; blank lines and
                  '#'/'//' comments are ignored
    --auto        scrape the pipe-table rows of docs/VERIFIED-MODEL-URLS.md
                  (the repo's verified-URL manifest): the FIRST backticked URL
                  per row - rows that also carry a second URL (the
                  safetensors/ONNX twin in the notes) only check the first -
                  while EXCLUDED/MANUAL rows never contribute one

Output: one aligned line per URL ('OK  200  1.4 MB  .pth  <url>' /
'FAIL 404 ...' / 'RATE-LIMITED 429 ...'), a final summary count, exit code 1
when any URL FAILs (warnings and RATE-LIMITED entries do not fail the run -
a rate-limited probe is a property of the sandbox's egress, not of the URL).

    python scripts/verify_model_urls.py --auto [--sniff]
    python scripts/verify_model_urls.py --file my-urls.txt
"""

import argparse
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
from collections import namedtuple

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIFIED_URLS_DOC = os.path.join(REPO_ROOT, 'docs', 'VERIFIED-MODEL-URLS.md')

VERIFIER_UA = 'Mozilla/5.0 (compatible; HG-ESR-NET url-verifier)'
REQUEST_TIMEOUT = 30  # seconds, per request (same budget as colab_batch_runner's --check-urls HEAD)
POLITE_SLEEP = 0.5  # seconds between consecutive HTTP requests
SNIFF_BYTES = 16  # the only body bytes this tool ever fetches, per URL

# First backticked http(s) URL in a markdown table row; rows with a twin URL
# (safetensors/ONNX note) intentionally contribute only the first one.
ROW_URL_RE = re.compile(r'`(https?://[^`\s]+)`')
# Rows that carry no fetchable checkpoint URL (the doc's own markers).
EXCLUDED_RE = re.compile(r'\b(EXCLUDED|MANUAL)\b')
# Extension embedded in a URL or a Format column ('.../file.pth/file' -> '.pth').
FORMAT_RE = re.compile(r'\.(pth|safetensors|onnx|ckpt|pt)(?=$|[/?#\s)])')

Entry = namedtuple('Entry', 'name url declared')
Result = namedtuple('Result', 'status code size note header ctype')

# The magic-byte tests live in the repo's own loader; scripts/ is not a
# package, so the repo root goes on sys.path first. `import realesrgan` is the
# inference-only import documented in realesrgan/__init__.py (no basicsr
# needed) - the warning it emits in a basicsr-free environment is suppressed
# here to keep this tool's stdout clean.
sys.path.insert(0, REPO_ROOT)
with warnings.catch_warnings():
    warnings.simplefilter('ignore')
    from realesrgan.universal_loader import looks_like_onnx_header  # noqa: E402

# ---------------------------------------------------------------------------
# Manifest parsing
# ---------------------------------------------------------------------------


def parse_verified_doc(path):
    """Scrape the pipe-table rows of docs/VERIFIED-MODEL-URLS.md into entries.

    A row contributes its first backticked http(s) URL; the doc's Format column
    ('.pth', '.safetensors', ...) is kept as the declared format for the --sniff
    cross-check. EXCLUDED/MANUAL rows (e.g. the video-only TSCUNet entry) have
    no fetchable checkpoint URL and never contribute one; header and separator
    rows carry no backticked URL and are skipped by the same regex.
    """
    entries = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('|') or EXCLUDED_RE.search(line):
                continue
            url_match = ROW_URL_RE.search(line)
            if not url_match:
                continue
            cells = [c.strip() for c in line.strip('|').split('|')]
            declared = normalize_format('.' + FORMAT_RE.search(cells[2]).group(1)) \
                if len(cells) > 2 and FORMAT_RE.search(cells[2]) else None
            entries.append(Entry(name=cells[0], url=url_match.group(1), declared=declared))
    return entries


def parse_url_file(path):
    """--file entries: one URL per line, optionally 'Name|URL'. Blank lines and
    '#'/'//' comments are ignored. The declared format is whatever extension is
    embedded in the URL (Format-column equivalent for cross-checks)."""
    entries = []
    with open(path, encoding='utf-8') as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith('#') or line.startswith('//'):
                continue
            if '|' in line:
                name, _, url = line.partition('|')
                name, url = name.strip(), url.strip()
            else:
                name, url = '', line
            if not url.startswith(('http://', 'https://')):
                print(f'[SKIP] line {line_no}: not an http(s) URL: {line[:80]}')
                continue
            entries.append(Entry(name=name or derive_name(url), url=url, declared=url_ext(url)))
    return entries


def derive_name(url):
    """Label for an unnamed URL: its last path segment."""
    tail = urllib.parse.urlparse(url).path.rstrip('/').split('/')[-1]
    return tail or url


def short_url(url, max_path=48):
    """Effective URL after redirects, display-shortened: GitHub's release-assets
    targets embed hundreds of signed-URL query characters, which would bury the
    table - so scheme://host plus a bounded path prefix is reported instead
    (the full target is trivially re-derivable from the manifest URL)."""
    parts = urllib.parse.urlparse(url)
    path = parts.path
    if len(path) > max_path:
        path = path[:max_path] + '...'
    return f'{parts.scheme}://{parts.netloc}{path}'


def url_ext(url):
    """Extension embedded in the URL when there is one ('.pth' / '.safetensors' / ...)."""
    match = FORMAT_RE.search(url)
    return '.' + match.group(1) if match else None


def normalize_format(fmt):
    """Collapse the torch-checkpoint family onto one label: the loader treats
    .pth / .ckpt / .pt as one verdict (torch.load), so the --sniff cross-check
    must not warn about that spelling difference."""
    return '.pth' if fmt in ('.ckpt', '.pt') else fmt


# ---------------------------------------------------------------------------
# Probing (HEAD first, 16-byte ranged GET fallback - never a body download)
# ---------------------------------------------------------------------------


def probe(url, sniff=False):
    """HEAD-probe one URL, falling back to a 16-byte ranged GET when the host
    rejects HEAD (HuggingFace's CDN: 405/429).

    A 429/405 (or 403) HEAD followed by a successful ranged GET still counts as
    OK - the fallback is noted on the line. With sniff=True a ranged GET is
    issued after a successful HEAD as well, so the 16-byte header is available
    for format prediction; the response is closed after 16 bytes either way.
    """
    code, size, note, header, ctype = None, None, '', b'', ''

    req = urllib.request.Request(url, method='HEAD', headers={'User-Agent': VERIFIER_UA})
    try:
        with urllib.request.urlopen(
                req,
                timeout=REQUEST_TIMEOUT) as resp:  # nosec B310 - https URLs come from the repo's own verified manifest
            code = getattr(resp, 'status', None) or getattr(resp, 'code', 0)
            size = content_length(resp.headers)
            ctype = resp.headers.get('Content-Type', '') or ''
            final = resp.geturl()
            if final != url:
                note = f'-> {short_url(final)}'
    except urllib.error.HTTPError as head_error:
        time.sleep(POLITE_SLEEP)
        get_code, get_total, get_final, header, get_ctype, get_error = ranged_get(url)
        if get_code is not None and 200 <= get_code < 300:
            if get_final != url:
                note = f'-> {short_url(get_final)} '
            note += f'(HEAD {head_error.code} -> ranged GET OK)'
            return Result('OK', get_code, get_total, note, header, get_ctype)
        code = getattr(get_error, 'code', None) or head_error.code
        status = 'RATE-LIMITED' if code == 429 else 'FAIL'
        detail = getattr(get_error, 'code', None) or str(get_error)
        return Result(status, code, None, f'HEAD {head_error.code}, ranged GET {detail}', b'', '')
    except (urllib.error.URLError, OSError) as e:
        return Result('FAIL', None, None, str(e), b'', '')

    if sniff:
        time.sleep(POLITE_SLEEP)
        get_code, get_total, _final, header, get_ctype, get_error = ranged_get(url)
        if get_code is not None and 200 <= get_code < 300:
            ctype = get_ctype or ctype
            if size is None and get_total is not None:
                size = get_total
            detail = '(sniff skipped: HTML share page, --dfl scrapes the direct link)' \
                if 'text/html' in ctype.lower() else '(+16 B sniffed)'
        else:
            detail = f'(sniff GET {getattr(get_error, "code", None) or str(get_error)})'
        note = (note + ' ' if note else '') + detail
    return Result('OK', code, size, note, header, ctype)


def ranged_get(url):
    """GET only the first SNIFF_BYTES of `url` (Range: bytes=0-15).

    Returns (status, total_size_or_None, final_url, header_bytes, content_type,
    error_or_None) - on any error the status is None and `error` carries the
    HTTPError/URLError. On a 206 the file total comes from Content-Range (a
    206's Content-Length is just the 16-byte range); a host that ignores the
    Range header answers 200 with the full Content-Length, and the response is
    closed after the 16-byte read so it still cannot push more than that.
    """
    req = urllib.request.Request(url, headers={'User-Agent': VERIFIER_UA, 'Range': 'bytes=0-15'})
    try:
        with urllib.request.urlopen(
                req,
                timeout=REQUEST_TIMEOUT) as resp:  # nosec B310 - https URLs come from the repo's own verified manifest
            code = getattr(resp, 'status', None) or getattr(resp, 'code', 0)
            body = resp.read(SNIFF_BYTES)
            ctype = resp.headers.get('Content-Type', '') or ''
            total = content_range_total(resp.headers) if code == 206 else content_length(resp.headers)
            return code, total, resp.geturl(), body, ctype, None
    except (urllib.error.HTTPError, urllib.error.URLError, OSError) as e:
        return None, None, url, b'', '', e


def content_length(headers):
    """Integer Content-Length of a response, or None when absent/invalid."""
    raw = headers.get('Content-Length') if headers else None
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def content_range_total(headers):
    """Total size from a Content-Range header ('bytes 0-15/139792588')."""
    raw = headers.get('Content-Range') if headers else None
    if raw and '/' in raw:
        total = raw.rsplit('/', 1)[-1].strip()
        if total.isdigit():
            return int(total)
    return None


# ---------------------------------------------------------------------------
# Format prediction (same magic-byte tests as universal_loader) and reporting
# ---------------------------------------------------------------------------


def predict_format(header):
    """Map a fetched file header onto the display vocabulary '.onnx' /
    '.safetensors' / '.pth' using the SAME tests as
    realesrgan.universal_loader.detect_checkpoint_format:
    looks_like_onnx_header for the ONNX protobuf tag (0x08 + small varint), the
    8-byte little-endian header length followed by a JSON '{' for safetensors,
    everything else torch (zip archives and legacy pickles share one verdict;
    '.pth' is the display label)."""
    if looks_like_onnx_header(header):
        return '.onnx'
    if len(header) >= 9 and header[8:9] == b'{':
        return '.safetensors'
    return '.pth'


def predicted_label(result):
    """The sniffed format for a probe result, or None when there is no header
    or the bytes are an HTML share page (MediaFire links in the manifest are
    share pages - --dfl scrapes the direct download link from them, so their
    bytes say nothing about the checkpoint itself)."""
    if not result.header or 'text/html' in (result.ctype or '').lower():
        return None
    return predict_format(result.header)


def sniff_warnings(entry, predicted):
    """Disagreements between the sniffed format and what the URL embeds / the
    manifest's Format column declares. Empty when nothing was sniffed or
    everything agrees; warnings never affect the exit code."""
    if predicted is None:
        return []
    expected = {normalize_format(fmt) for fmt in (entry.declared, url_ext(entry.url)) if fmt}
    unexpected = sorted(expected - {predicted})
    if not unexpected:
        return []
    return [f'sniffed {predicted} but {"/".join(unexpected)} declared/embedded']


def human_size(size):
    """'1.4 MB' style size, or '-' when the host sent no length header."""
    if size is None:
        return '-'
    if size < 1024:
        return f'{size} B'
    if size < 1024**2:
        return f'{size / 1024:.1f} KB'
    if size < 1024**3:
        return f'{size / 1024 ** 2:.1f} MB'
    return f'{size / 1024 ** 3:.2f} GB'


def print_report(results, sniff):
    """Aligned per-URL lines, sniff warnings, final summary. Returns the exit
    code: 1 only when at least one URL FAILed."""
    rows = []
    all_warnings = []
    for entry, result in results:
        predicted = predicted_label(result) if sniff else None
        if predicted is not None:
            fmt_label = predicted
        elif sniff and result.header and 'text/html' in (result.ctype or '').lower():
            fmt_label = '(html)'
        else:
            fmt_label = entry.declared or url_ext(entry.url) or '-'
        rows.append((result.status, '-' if result.code is None else str(result.code), human_size(result.size),
                     fmt_label, entry.url, result.note))
        all_warnings.extend((entry.name, warning) for warning in sniff_warnings(entry, predicted))

    status_w = max(len('STATUS'), max(len(row[0]) for row in rows))
    code_w = max(len('CODE'), max(len(row[1]) for row in rows))
    size_w = max(len('SIZE'), max(len(row[2]) for row in rows))
    fmt_w = max(len('FORMAT'), max(len(row[3]) for row in rows))
    print(f'{"STATUS":<{status_w}}  {"CODE":>{code_w}}  {"SIZE":>{size_w}}  '
          f'{"FORMAT":<{fmt_w}}  URL')
    for status, code, size, fmt_label, url, note in rows:
        line = f'{status:<{status_w}}  {code:>{code_w}}  {size:>{size_w}}  {fmt_label:<{fmt_w}}  {url}'
        if note:
            line += f'  [{note}]'
        print(line)
    if all_warnings:
        print()
        for name, warning in all_warnings:
            print(f'WARN {name}: {warning}')

    ok = sum(1 for _, result in results if result.status == 'OK')
    rate_limited = sum(1 for _, result in results if result.status == 'RATE-LIMITED')
    failed = sum(1 for _, result in results if result.status == 'FAIL')
    print()
    print(f'[SUMMARY] {len(results)} URL(s): OK {ok}, FAIL {failed}, RATE-LIMITED {rate_limited}' +
          (f', warnings {len(all_warnings)}' if all_warnings else ''))
    return 1 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        '--file',
        type=str,
        default=None,
        metavar='PATH',
        help='Text file with one URL per line, optionally "Name|URL"; blank lines '
        'and # or // comments are ignored')
    source.add_argument(
        '--auto',
        action='store_true',
        help='Scrape the pipe-table rows of docs/VERIFIED-MODEL-URLS.md: first '
        'backticked URL per row, EXCLUDED/MANUAL rows skipped (default)')
    parser.add_argument(
        '--sniff',
        action='store_true',
        help='Also fetch the first 16 bytes of each URL and predict the checkpoint '
        'format with the loader\'s magic-byte tests; warns (never fails) when '
        'the prediction disagrees with the URL/manifest extension')
    args = parser.parse_args()

    if args.file:
        source_desc = f'--file {args.file}'
        if not os.path.isfile(args.file):
            raise SystemExit(f'--file does not exist: {args.file}')
        entries = parse_url_file(args.file)
    else:
        if not os.path.isfile(VERIFIED_URLS_DOC):
            raise SystemExit(f'{VERIFIED_URLS_DOC} not found - pass --file instead of --auto')
        source_desc = f'--auto {VERIFIED_URLS_DOC}'
        entries = parse_verified_doc(VERIFIED_URLS_DOC)
    if not entries:
        raise SystemExit(f'no URLs parsed from {source_desc}')

    print(f'[MANIFEST] {len(entries)} URL(s) from {source_desc}')
    results = []
    for index, entry in enumerate(entries, 1):
        if index > 1:
            time.sleep(POLITE_SLEEP)
        print(f'[{index}/{len(entries)}] probing {entry.name} ...')
        results.append((entry, probe(entry.url, sniff=args.sniff)))

    print()
    return print_report(results, args.sniff)


if __name__ == '__main__':
    sys.exit(main())
