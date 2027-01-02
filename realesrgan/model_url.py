"""
URL-based model input for HG-ESR-NET.

Lets a caller point --model_url at a link a user was given (most commonly a
Google Drive share link, since that's how the vast majority of OpenModelDB
and community-trained checkpoints are distributed) instead of requiring
them to manually download the file and pass a local --model_path first.

This module only resolves a URL down to a local file path - it does NOT
touch architecture detection or loading (that's universal_loader.py's job).
"""

import base64
import hashlib
import html as html_mod
import logging
import os
import re
import urllib.error
import urllib.request
from urllib.parse import urlparse

logger = logging.getLogger('realesrgan.model_url')


def _url_host(url: str):
    """Lowercased hostname of `url`, or '' if it can't be parsed.

    Host matching must be done on the parsed hostname, never on substring
    containment ('trusted.com' also matches https://evil.com/?x=trusted.com).
    """
    try:
        return (urlparse(url).hostname or '').lower()
    except ValueError:
        return ''


# Where downloaded-by-URL models are cached between runs, relative to the
# project root - separate from weights/ (used for the 6 official -n models)
# so the two caches don't collide or get confused with each other.
_URL_CACHE_SUBDIR = 'weights/from_url'


class ModelURLError(Exception):
    """Raised when a --model_url can't be resolved to a downloadable file."""
    pass


def _gdrive_file_id(url: str):
    """Extract the file ID from any common Google Drive share-link shape.
    Returns None if `url` doesn't look like a Google Drive link at all."""
    patterns = [
        r'drive\.google\.com/file/d/([a-zA-Z0-9_-]+)',  # .../file/d/<id>/view
        r'drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)',  # .../open?id=<id>
        r'drive\.google\.com/uc\?id=([a-zA-Z0-9_-]+)',  # already a direct-ish link
        r'[?&]id=([a-zA-Z0-9_-]+)',  # any other ...?id=<id> variant
    ]
    for pattern in patterns:
        m = re.search(pattern, url)
        if m:
            return m.group(1)
    return None


def _hf_direct_url(url: str):
    """Convert a HuggingFace web link to a direct-download link.

    https://huggingface.co/<owner>/<repo>/blob/<revision>/<path>
      -> https://huggingface.co/<owner>/<repo>/resolve/<revision>/<path>
    Links already using /resolve/ pass through unchanged. Returns None for
    anything that isn't a HuggingFace file link.
    """
    m = re.match(r'https?://huggingface\.co/(.+?)/(?:blob|resolve)/(.+)$', url)
    if m:
        return f'https://huggingface.co/{m.group(1)}/resolve/{m.group(2)}'
    return None


def _civitai_direct_url(url: str):
    """Convert a CivitAI model page to its API download endpoint.

    https://civitai.com/models/<id>[/slug][?modelVersionId=<vid>]
      -> https://civitai.com/api/download/models/<vid>   (if version given)
      -> https://civitai.com/api/download/models/<id>    (latest version)
    Returns None for anything that isn't a CivitAI model link.
    """
    m = re.match(r'https?://(?:www\.)?civitai\.com/models/(\d+)(?:/[^/?]*)?(?:\?.*)?$', url)
    if not m:
        return None
    version = re.search(r'[?&]modelVersionId=(\d+)', url)
    target_id = version.group(1) if version else m.group(1)
    return f'https://civitai.com/api/download/models/{target_id}'


def _github_gitlab_direct_url(url: str):
    """Convert a GitHub/GitLab web blob page to a raw download link.

    https://github.com/<owner>/<repo>/blob/<ref>/<path>
      -> https://raw.githubusercontent.com/<owner>/<repo>/<ref>/<path>
    https://gitlab.com/<owner>/<repo>/-/blob/<ref>/<path>
      -> https://gitlab.com/<owner>/<repo>/-/raw/<ref>/<path>
    Returns None for anything that isn't a blob page (release/asset URLs are
    already direct and pass through untouched).
    """
    m = re.match(r'https?://github\.com/([^/]+)/([^/]+)/blob/(.+)$', url)
    if m:
        return f'https://raw.githubusercontent.com/{m.group(1)}/{m.group(2)}/{m.group(3)}'
    m = re.match(r'https?://(?:www\.)?gitlab\.com/(.+?)/-/blob/(.+)$', url)
    if m:
        return f'https://gitlab.com/{m.group(1)}/-/raw/{m.group(2)}'
    return None


def _onedrive_direct_url(url: str):
    """Convert a OneDrive / SharePoint / 1drv.ms share link to a direct
    download via the OneDrive shares API.

    Any share URL shaped like https://1drv.ms/..., https://onedrive.live.com/...
    or https://<tenant>.sharepoint.com/... is encoded base64url, prefixed with
    "u!" and passed to the API's /shares/{token}/root/content endpoint, which
    serves the file bytes directly. Already-direct api.onedrive.com links and
    non-share URLs return None.
    """
    if _url_host(url) == 'api.onedrive.com':
        return None
    if not re.match(
            r'https?://(?:www\.)?(?:1drv\.ms|onedrive\.live\.com|'
            r'[a-z0-9-]+(?:\.[a-z0-9-]+)*\.sharepoint\.com)/', url, re.IGNORECASE):
        return None
    token = 'u!' + base64.urlsafe_b64encode(url.encode('utf-8')).decode('ascii').rstrip('=')
    return f'https://api.onedrive.com/v1.0/shares/{token}/root/content'


def _is_mediafire_share(url: str):
    return _url_host(url) in ('mediafire.com', 'www.mediafire.com') and urlparse(url).path.startswith(
        ('/file/', '/download/'))


def _extract_mediafire_direct(page_html: str):
    """Pull the direct-download URL out of a MediaFire share page.

    The page embeds the real download link on a downloadNNN.mediafire.com
    host. Only links on *.mediafire.com are accepted - a crafted share page
    must not be able to make this module fetch an arbitrary host.
    Returns None if the page carries no (valid-host) download link, which is
    also how MediaFire serves invalid/deleted/captcha pages.
    """
    candidates = re.findall(r'https://download[0-9]+\.mediafire\.com/[^"\'\s<>]+', page_html)
    for candidate in candidates:
        direct = html_mod.unescape(candidate)
        if re.match(r'https://download[0-9]+\.mediafire\.com/', direct):
            return direct
    return None


def _resolve_mediafire_url(share_url: str, timeout: float = 60):
    """Fetch a MediaFire share page and return its direct-download URL."""
    if not share_url.startswith(('http://', 'https://')):
        raise ModelURLError(f'Unsupported MediaFire share URL scheme: {share_url}')
    req = urllib.request.Request(
        share_url, headers={'User-Agent': 'Mozilla/5.0 (compatible; HG-ESR-NET model downloader)'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310 - scheme validated above
            page_html = resp.read().decode('utf-8', 'replace')
    except (urllib.error.URLError, OSError) as e:
        raise ModelURLError(f'Could not fetch the MediaFire share page {share_url}: {e}') from e
    direct = _extract_mediafire_direct(page_html)
    if direct is None:
        raise ModelURLError(f'No download link found on the MediaFire page {share_url}. The file may be '
                            f'deleted, private, or gated behind a captcha/login.')
    logger.info('[model_url] Resolved MediaFire share link -> direct download')
    return direct


def normalize_model_url(url: str) -> str:
    """Turn a user-facing share link into a direct-downloadable URL.

    Handles the common share-link shapes (``--dfl`` / ``--model_url``):
      - Google Drive share links -> drive.google.com/uc?export=download&id=<id>
      - HuggingFace blob links   -> huggingface.co/.../resolve/...
      - CivitAI model pages      -> civitai.com/api/download/models/<id>
        (honors ?modelVersionId= for a specific version)
      - GitHub / GitLab blob pages -> raw.githubusercontent.com / .../-/raw/...
      - OneDrive / SharePoint / 1drv.ms share links -> the OneDrive shares API
        (api.onedrive.com/.../root/content)
      - MediaFire share pages need an extra HTTP fetch (the direct link is
        embedded in the page HTML), so they are resolved in
        resolve_model_url(), not here - they pass through unchanged.
      - Anything else is returned unchanged (assumed to already be a direct
        download link - GitHub releases, HuggingFace resolve/ URLs, etc.)
    """
    converted = (
        _hf_direct_url(url) or _civitai_direct_url(url) or _github_gitlab_direct_url(url) or _onedrive_direct_url(url))
    if converted:
        logger.info(f'[model_url] Normalized share link -> {converted}')
        return converted

    if _url_host(url) in ('drive.google.com', 'drive.usercontent.google.com', 'docs.google.com'):
        file_id = _gdrive_file_id(url)
        if file_id is None:
            raise ModelURLError(f'This looks like a Google Drive link but no file ID could be extracted: {url}\n'
                                'Expected a link shaped like https://drive.google.com/file/d/<ID>/view?usp=sharing '
                                'or https://drive.google.com/open?id=<ID>.')
        direct = f'https://drive.google.com/uc?export=download&id={file_id}'
        logger.info(f'[model_url] Normalized Google Drive link -> {direct}')
        return direct

    if not url.startswith('https://') and not url.startswith('http://'):
        raise ModelURLError(f'--model_url must be an http(s) URL, got: {url}')

    return url


def _cache_filename(url: str, file_id: str = None) -> str:
    """Deterministic local filename for a given URL, so re-running with the
    same --model_url reuses the cached download instead of re-fetching."""
    if file_id:
        base = f'gdrive_{file_id}'
    else:
        base = hashlib.sha256(url.encode('utf-8')).hexdigest()[:16]
    return base  # extension is unknown until headers/content are seen; appended by the downloader


def _sniff_checkpoint_extension(path: str) -> str:
    """Infer the checkpoint format from the file's magic bytes, not its name.

    universal_loader dispatches on the file extension, and download URLs often
    carry no useful filename (Google Drive serves everything as 'download'),
    so the extension has to come from the content itself. The actual byte
    inspection lives in universal_loader.detect_checkpoint_format (shared with
    the loader so both can never disagree about a format):
      - ONNX protobuf: tag byte 0x08 + small ir_version varint (real pytorch
        exports start 08 08 12 .. 'pytorch' - there is NO 'ONNX' magic string
        at any fixed offset; the old offset-4 check mislabeled every real
        ONNX file as .pth, which then crashed torch.load with
        "invalid load key, '\\x08'")
      - safetensors: 8-byte little-endian header length, then '{' (JSON)
      - anything else (torch zip or legacy pickle .pth/.ckpt): '.pth',
        which torch.load handles for both shapes
    """
    from .universal_loader import detect_checkpoint_format  # local import: avoids pulling torch in at module load

    return {
        'onnx': '.onnx',
        'ort': '.ort',
        'safetensors': '.safetensors',
        'npz': '.npz',
        'torch': '.pth'
    }[detect_checkpoint_format(path)]


def resolve_model_url(url: str, root_dir: str, cache: bool = True) -> str:
    """Download (or reuse a cached download of) a model from `url`,
    returning a local file path suitable for RealESRGANer(model_path=...).

    Parameters
    ----------
    url : str
        Any share link or direct download URL for a model checkpoint.
    root_dir : str
        Project root - the cache lives under `<root_dir>/weights/from_url/`.
    cache : bool
        If True (default) and a matching file already exists in the cache,
        skip re-downloading. Set False to force a fresh download (e.g. if
        the link's target file changed).

    Returns
    -------
    str
        Local path to the downloaded checkpoint file.
    """
    from .utils import load_file_from_url  # local import: avoids a circular import at module load time

    direct_url = normalize_model_url(url)
    # MediaFire's direct link lives inside the share page's HTML, so it needs
    # a page fetch + scrape (strictly restricted to *.mediafire.com hosts) -
    # a pure string conversion like the other providers can't do this.
    if _is_mediafire_share(url):
        direct_url = _resolve_mediafire_url(url)
    file_id = _gdrive_file_id(url)
    cache_dir = os.path.join(root_dir, _URL_CACHE_SUBDIR)
    os.makedirs(cache_dir, exist_ok=True)

    base_name = _cache_filename(url, file_id)
    # If a cached file with this base name (any extension) already exists, reuse it.
    if cache:
        for existing in os.listdir(cache_dir):
            if os.path.splitext(existing)[0] == base_name:
                if existing.endswith('.part'):
                    continue  # partial download from an interrupted run - never serve it as a cached model
                path = os.path.join(cache_dir, existing)
                # Re-check the cached file's extension against its actual bytes.
                # Caches written by older, mis-sniffing versions can carry the
                # wrong extension (e.g. an ONNX model stored as .pth), and the
                # loader would then crash on those files forever without this
                # one-time rename.
                correct_ext = _sniff_checkpoint_extension(path)
                if os.path.splitext(existing)[1] != correct_ext:
                    fixed = os.path.join(cache_dir, base_name + correct_ext)
                    os.replace(path, fixed)
                    logger.warning(f'[model_url] Cached file {existing} had the wrong extension for its '
                                   f'contents - renamed to {os.path.basename(fixed)}.')
                    path = fixed
                logger.info(f'[model_url] Using cached download: {path}')
                return path

    logger.info(f'[model_url] Downloading model from {direct_url} ...')
    # Always download under the deterministic cache name, never the URL's own
    # basename: two different URLs can share a basename (e.g. Drive serves
    # every file as 'download'; or .../get?id=1 vs .../get?id=2), and
    # load_file_from_url skips downloading when its destination exists - so
    # URL-based names would silently serve the WRONG cached model.
    try:
        downloaded_path = load_file_from_url(url=direct_url, model_dir=cache_dir, progress=True, file_name=base_name)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            release_hint = ''
            marker = '/releases/download/'
            if marker in direct_url:
                tag = direct_url.split(marker, 1)[1].split('/', 1)[0]
                release_hint = (f' Check the exact tag and asset name on '
                                f'{direct_url.split(marker, 1)[0]}/releases/tag/{tag} - the asset may have '
                                f'been renamed (e.g. hyphens vs underscores) or the tag changed.')
            raise ModelURLError(f'Download failed: HTTP 404 Not Found for {direct_url}.{release_hint}') from e
        raise ModelURLError(f'Download failed: HTTP {e.code} {e.reason} for {direct_url}.') from e
    except urllib.error.URLError as e:
        raise ModelURLError(f'Download failed: could not reach {direct_url} ({e.reason}).') from e

    # The cache name carries no extension, and universal_loader dispatches on
    # the extension (.pth/.safetensors/.onnx/.ckpt) - so append the extension
    # inferred from the file's magic bytes.
    ext = os.path.splitext(downloaded_path)[1]
    if ext not in ('.pth', '.pt', '.ckpt', '.safetensors', '.onnx'):
        target = os.path.join(cache_dir, base_name + _sniff_checkpoint_extension(downloaded_path))
        if downloaded_path != target:
            os.replace(downloaded_path, target)
            downloaded_path = target

    logger.info(f'[model_url] Model downloaded to {downloaded_path}')
    return downloaded_path
