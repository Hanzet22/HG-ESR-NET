"""Download the CI smoke-test model from OpenModelDB and verify its integrity.

The fixture is 8x-BoyMeBob-Redux
(https://openmodeldb.info/models/8x-BoyMeBob-Redux), an 8x ESRGAN+ checkpoint
by Joey (64nf / 23nb, RGB, 67,690,702 bytes), used by
`.github/workflows/tests.yml` as a real-world end-to-end test model. It is
downloaded at test time and never committed, because its license
(CC-BY-NC-SA-4.0) does not permit redistribution.

OpenModelDB serves this file through a pCloud share link that resolves to a
JavaScript landing page, so the download URL is not directly linkable. The
official pCloud API resolves the share code plus a file id (recovered once
from the landing page; update it if the author ever re-uploads the model) to
a temporary download host. The expected SHA-256 is taken from OpenModelDB's
own metadata, so a corrupted or silently replaced download fails loudly
instead of feeding a broken checkpoint to the test matrix. If the file is
already present with the correct hash, the download is skipped so CI can
cache it.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request

MODEL_ID = '8x-BoyMeBob-Redux'
PCLOUD_CODE = 'kZy6TKXZruJNkiysJ3R2fqxMra9RQQquMczV'
PCLOUD_FILEID = '32633226861'
EXPECTED_SHA256 = '8631be6b3eb0bc0b7289c563dff93cffd01aa35c0910c7c2f2687858d28aad24'
EXPECTED_SIZE = 67690702


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_pcloud_url():
    api = 'https://api.pcloud.com/getpublinkdownload?' + urllib.parse.urlencode({
        'code': PCLOUD_CODE,
        'fileid': PCLOUD_FILEID,
    })
    request = urllib.request.Request(api, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(
            request, timeout=60) as response:  # nosec B310 - hardcoded https://api.pcloud.com endpoint
        data = json.load(response)
    if data.get('result') != 0:
        raise SystemExit(f'pCloud API error {data.get("result")} for {MODEL_ID} - the share link may '
                         f'have been re-uploaded; check {MODEL_ID} on OpenModelDB and update '
                         f'PCLOUD_CODE / PCLOUD_FILEID in this script.')
    return f'https://{data["hosts"][0]}{data["path"]}'


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        '--dest',
        default=os.path.join('weights', 'test-models', MODEL_ID + '.pth'),
        help='Destination path for the downloaded checkpoint')
    args = parser.parse_args()

    if os.path.isfile(args.dest):
        actual = sha256_of(args.dest)
        if actual == EXPECTED_SHA256:
            print(f'{MODEL_ID} already present and verified: {args.dest}')
            return
        print(f'{MODEL_ID} exists at {args.dest} but its hash changed ({actual}); re-downloading.')
        os.remove(args.dest)

    url = resolve_pcloud_url()
    if not url.startswith(('http://', 'https://')):
        raise ValueError(f'Unexpected download URL scheme: {url}')
    os.makedirs(os.path.dirname(os.path.abspath(args.dest)), exist_ok=True)
    print(f'Downloading {MODEL_ID} ({EXPECTED_SIZE:,} bytes)...')
    urllib.request.urlretrieve(url, args.dest)  # nosec B310 - scheme validated above

    actual = sha256_of(args.dest)
    if actual != EXPECTED_SHA256:
        os.remove(args.dest)
        raise SystemExit(f'SHA-256 mismatch for {MODEL_ID}: expected {EXPECTED_SHA256}, got {actual}. '
                         f'The download is corrupted or tampered with; the file has been removed.')
    print(f'OK  {args.dest}  ({os.path.getsize(args.dest):,} bytes, sha256 verified)')


if __name__ == '__main__':
    sys.exit(main())
