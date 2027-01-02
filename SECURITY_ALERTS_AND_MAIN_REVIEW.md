# HG-ESR-NET --- Consolidated Security Alerts & Main Branch Review

> **Review snapshot:** 2027-01-02\
> **Repository:**
> [Hanzet22/HG-ESR-NET](https://github.com/Hanzet22/HG-ESR-NET)\
> **Branch reviewed:** `main`\
> **Scope:** Alerts pasted by the repository owner in this conversation,
> plus a static review of selected source/configuration files fetched
> from `main`.\
> **Important:** Alert counts and titles below are transcribed from the
> supplied GitHub Code Scanning output; they are not a fresh export of
> GitHub's alert API. This review is not a runtime test, penetration
> test, or exhaustive line-by-line audit of all 1,166 tree entries.

------------------------------------------------------------------------

## 1. Executive summary

### Alert inventory from the supplied output

  ------------------------------------------------------------------------
  Severity                             Alert records Notes
  --------------------- ---------------------------- ---------------------
  Critical                                         8 Includes duplicate
                                                     alert records for
                                                     some CVEs

  High                                            23 7 additional Pillow
                                                     alerts were supplied
                                                     after the earlier
                                                     inventory

  Medium                                          48 Includes duplicate
                                                     CVE records

  Warning                                          1 Pillow advisory

  Low                                              1 Scorecard CII Best
                                                     Practices

  **Total**                                   **81** Alert records, not
                                                     unique
                                                     vulnerabilities
  ------------------------------------------------------------------------

These 81 records must **not** be described as 81 unique vulnerabilities.
The list contains duplicate CVE alert records and Scorecard policy
checks. Scorecard findings are supply-chain/security-posture signals,
not automatically exploitable application vulnerabilities.

### Main conclusions

1.  **Pillow is the dominant dependency-alert cluster.** The alerts
    point to many different Pillow parsers, decoders, encoders, font
    handlers, and image operations. `requirements.txt` currently says
    `Pillow>=10.3.0`, with no upper bound, so a clean install can
    resolve to a current release while older environments/lockfiles may
    retain vulnerable versions. The alert's affected-version range and
    the exact installed version must be checked per advisory before
    choosing a fix.
2.  **There is a separate `ws` dependency cluster** in
    `package-lock.json` (four High alerts). Confirm which package
    introduces `ws`, whether it is production or development-only, and
    which exact version is locked.
3.  **Several Scorecard High findings are workflow/repository hardening
    checks.** The fetched workflows already contain some least-privilege
    permissions and SHA-pinned actions, but pinning is inconsistent. The
    `tests.yml` workflow is manual-only, so CI coverage is not
    automatically exercised on pushes/PRs at present.
4.  **A clear training-path bug exists in
    `realesrgan/data/realesrgan_dataset.py`:** the retry fallback uses
    `random.randint(0, self.__len__())`, whose upper endpoint is
    inclusive and can equal the dataset length. It can therefore select
    an out-of-range index. The same retry path can also reach
    `imgfrombytes(img_bytes)` without a guaranteed successful read.
5.  **The deployment recipe `cog.yaml` is stale relative to the current
    dependency declaration:** it pins Torch 2.1.2 / torchvision 0.16.2 /
    Pillow 10.2.0 / safetensors 0.4.3, while `requirements.txt` now
    requires a newer Torch family and Pillow \>=10.3.0. This can cause
    environment divergence and undermines reproducibility.
6.  **No source changes were made.** This document is a review artifact
    and triage plan only.

------------------------------------------------------------------------

## 2. Critical alerts (8 records)

All were reported by `osv-scanner` against `requirements.txt` line 1 on
`main`.

  ---------------------------------------------------------------------------------------------------------------------
                                                                      Alert Advisory              Reported issue
  ------------------------------------------------------------------------- --------------------- ---------------------
    [#93](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/93) CVE-2026-112902       Pillow memory
                                                                                                  disclosure and
                                                                                                  segfault in libtiff
                                                                                                  encoder via crafted
                                                                                                  TIFF tags

    [#85](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/85) CVE-2026-112403       Pillow heap buffer
                                                                                                  overflow in
                                                                                                  `ImagingJpegDecode`

    [#83](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/83) CVE-2026-112398       Pillow heap buffer
                                                                                                  overflow in FlashPix
                                                                                                  (FPX) JPEG decoding,
                                                                                                  potentially leading
                                                                                                  to code execution

    [#60](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/60) CVE-2026-112902       Duplicate record of
                                                                                                  the libtiff encoder
                                                                                                  issue

    [#53](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/53) CVE-2026-112900       Pillow argument
                                                                                                  injection in
                                                                                                  Ghostscript call,
                                                                                                  potentially leading
                                                                                                  to RCE

    [#25](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/25) CVE-2026-112403       Duplicate record of
                                                                                                  the JPEG decoder
                                                                                                  issue

    [#16](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/16) CVE-2026-112398       Duplicate record of
                                                                                                  the FlashPix issue

      [#8](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/8) CVE-2026-112393       Pillow heap buffer
                                                                                                  overflow in
                                                                                                  `_tiffWriteProc` when
                                                                                                  saving TIFF to
                                                                                                  `BytesIO`
  ---------------------------------------------------------------------------------------------------------------------

**Unique CVE identifiers in this Critical group: 5.** Alert #93's detail
was supplied as `pillow@10.3.0`; do not assume that this exact version
applies to every alert without opening each alert's details.

------------------------------------------------------------------------

## 3. High alerts (23 records)

### 3.1 Pillow dependency advisories

All were reported by `osv-scanner` in `requirements.txt` line 1.

  --------------------------------------------------------------------------------------------------------------------------------
                                                                      Alert Advisory              Reported issue
  ------------------------------------------------------------------------- --------------------- --------------------------------
    [#17](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/17) CVE-2026-54060        `FontFile.compile()` calls
                                                                                                  `Image.new()` without
                                                                                                  `_decompression_bomb_check()`

    [#15](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/15) CVE-2026-112397       Out-of-bounds access in
                                                                                                  `_imagingmorph` on a zero-width
                                                                                                  image

    [#11](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/11) CVE-2026-55379        `BdfFontFile`: `Image.new()`
                                                                                                  without
                                                                                                  `_decompression_bomb_check()`;
                                                                                                  font-loading protection bypass

    [#10](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/10) CVE-2026-112394       P;2L and P;4L decoders may read
                                                                                                  1--3 bytes past the supplied
                                                                                                  buffer

      [#9](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/9) CVE-2026-96642        TarIO negative size field can
                                                                                                  cause an infinite CPU loop

      [#7](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/7) CVE-2026-112392       NULL dereference in
                                                                                                  `ImagingExpand` via rank filters
                                                                                                  on zero-size images

      [#4](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/4) CVE-2026-112390       Infinite loop in MIC `n_frames`
                                                                                                  when embedded TIFF is present

    [#92](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/92) CVE-2026-96644        Heap over-read in WMF/EMF
                                                                                                  rendering via 16-bit dimension
                                                                                                  truncation (Windows builds)

    [#91](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/91) CVE-2026-96642        TarIO negative size field can
                                                                                                  cause an infinite CPU loop

    [#89](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/89) CVE-2026-96637        Decompression-bomb check bypass
                                                                                                  in `SpiderImagePlugin.seek()`
                                                                                                  causing unbounded allocation DoS
  --------------------------------------------------------------------------------------------------------------------------------

### 3.2 WebSocket (`ws`) dependency advisories

All were reported by `osv-scanner` in `package-lock.json` line 1.

  -----------------------------------------------------------------------------------------------------------------------
                                                                        Alert Advisory              Reported issue
  --------------------------------------------------------------------------- --------------------- ---------------------
    [#138](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/138) CVE-2026-162252       DoS via uncaught
                                                                                                    `TypeError` when
                                                                                                    parsing WebSocket
                                                                                                    frames

    [#137](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/137) CVE-2026-162253       Memory exhaustion DoS
                                                                                                    via retained backing
                                                                                                    buffers

    [#136](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/136) CVE-2026-162250       DoS via unaborted
                                                                                                    decompression after
                                                                                                    payload limit is
                                                                                                    exceeded

    [#135](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/135) CVE-2026-162251       Event-loop blocking
                                                                                                    DoS while parsing
                                                                                                    WebSocket frames
  -----------------------------------------------------------------------------------------------------------------------

### 3.3 Scorecard High findings

These are Scorecard checks, not CVE advisories.

  ------------------------------------------------------------------------------------------------------------------------------------------
                                                                        Alert Check                    Reported location
  --------------------------------------------------------------------------- ------------------------ -------------------------------------
    [#118](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/118) Vulnerabilities          No file associated

    [#116](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/116) Code-Review              No file associated

    [#120](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/120) Token-Permissions        `.github/workflows/tests.yml`

    [#115](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/115) Dependency-Update-Tool   No file associated

      [#98](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/98) Token-Permissions        `.github/workflows/osv-scanner.yml`

      [#97](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/97) Token-Permissions        `.github/workflows/codeql.yml`

      [#96](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/96) Token-Permissions        `.github/workflows/bandit.yml`

      [#95](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/95) Token-Permissions        `.github/workflows/bandit.yml`

      [#94](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/94) Branch-Protection        No file associated
  ------------------------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 4. Medium alerts (48 records)

### 4.1 Pillow / PyTorch dependency advisories

All were reported by `osv-scanner` in `requirements.txt` line 1.

  ---------------------------------------------------------------------------------------------------------------------------------
                                                                        Alert Advisory              Reported issue
  --------------------------------------------------------------------------- --------------------- -------------------------------
    [#133](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/133) CVE-2026-137940       Pillow `ImageMath` integer
                                                                                                    division and modulo can trigger
                                                                                                    a hardware exception

      [#90](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/90) CVE-2026-96641        Reachable undefined behavior in
                                                                                                    Pillow native integer
                                                                                                    operations; potential DoS or
                                                                                                    logic-integrity impact

      [#88](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/88) CVE-2026-96636        Decompression-bomb protection
                                                                                                    bypass via multi-frame `seek()`
                                                                                                    in MPO/DCX

      [#77](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/77) CVE-2026-59198        Pillow TGA RLE encoder may
                                                                                                    serialize adjacent heap data
                                                                                                    into generated images

      [#72](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/72) CVE-2026-42310        PDF parsing trailer infinite
                                                                                                    loop (DoS)

      [#70](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/70) CVE-2026-55798        `WindowsViewer.get_command()`
                                                                                                    OS command injection via
                                                                                                    unescaped shell path

      [#62](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/62) CVE-2026-42308        Integer overflow when
                                                                                                    processing fonts

      [#55](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/55) CVE-2026-42308        Duplicate record of the font
                                                                                                    integer-overflow issue

      [#52](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/52) CVE-2026-112899       EPS `load(scale)` lets
                                                                                                    Ghostscript render beyond the
                                                                                                    decompression-bomb limit

      [#50](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/50) CVE-2025-3000         PyTorch memory corruption
                                                                                                    through `torch.jit.script`

      [#49](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/49) CVE-2026-112898       `Image.quantize()` with an
                                                                                                    empty palette leaks
                                                                                                    uninitialized stack memory

      [#48](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/48) CVE-2026-42310        Duplicate record of the PDF
                                                                                                    parsing trailer issue

      [#47](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/47) CVE-2025-3001         PyTorch memory corruption
                                                                                                    through `torch.lstm_cell`

      [#42](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/42) CVE-2026-96636        Duplicate record of the MPO/DCX
                                                                                                    multi-frame seek issue

      [#33](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/33) CVE-2026-59198        Duplicate record of the TGA RLE
                                                                                                    encoder issue

      [#32](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/32) CVE-2026-112891       Quadratic GIF comment copying
                                                                                                    during save

      [#23](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/23) CVE-2026-112401       Quadratic GIF comment
                                                                                                    concatenation can cause DoS in
                                                                                                    `Image.open()`

      [#14](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/14) CVE-2026-55798        Duplicate record of the
                                                                                                    WindowsViewer command-injection
                                                                                                    issue

      [#13](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/13) CVE-2026-96641        Duplicate record of the
                                                                                                    native-integer
                                                                                                    undefined-behavior issue

      [#12](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/12) CVE-2026-112395       Tiled-TIFF decoder reads past
                                                                                                    tile buffer in `copy4`
                                                                                                    (`Unpack.c:1290`)

        [#6](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/6) CVE-2026-112391       `PdfParser` can recurse without
                                                                                                    limit in `get_value()` and
                                                                                                    `linearize_page_tree()`

        [#5](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/5) CVE-2026-96638        BMP RLE decoder
                                                                                                    memory-amplification DoS via
                                                                                                    unbounded delta escape /
                                                                                                    absolute mode
  ---------------------------------------------------------------------------------------------------------------------------------

### 4.2 Earlier Medium records

  ----------------------------------------------------------------------------------------------------------------------------
                                                                        Alert Check / advisory      Reported location
  --------------------------------------------------------------------------- --------------------- --------------------------
    [#131](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/131) Scorecard: SAST       No file associated

    [#119](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/119) Scorecard: Fuzzing    No file associated

    [#147](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/147) Scorecard:            `tests.yml:122`
                                                                              Pinned-Dependencies   

    [#146](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/146) Scorecard:            `tests.yml:105`
                                                                              Pinned-Dependencies   

    [#145](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/145) Scorecard:            `tests.yml:100`
                                                                              Pinned-Dependencies   

    [#144](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/144) Scorecard:            `tests.yml:80`
                                                                              Pinned-Dependencies   

    [#143](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/143) Scorecard:            `tests.yml:79`
                                                                              Pinned-Dependencies   

    [#130](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/130) Scorecard:            `jekyll-gh-pages.yml:32`
                                                                              Pinned-Dependencies   

    [#129](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/129) Scorecard:            `jekyll-gh-pages.yml:30`
                                                                              Pinned-Dependencies   

    [#128](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/128) Scorecard:            `jekyll-gh-pages.yml:56`
                                                                              Pinned-Dependencies   

    [#127](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/127) Scorecard:            `jekyll-gh-pages.yml:44`
                                                                              Pinned-Dependencies   

    [#126](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/126) Scorecard:            `jekyll-gh-pages.yml:39`
                                                                              Pinned-Dependencies   

    [#123](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/123) Scorecard:            `tests.yml:58`
                                                                              Pinned-Dependencies   

    [#122](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/122) Scorecard:            `tests.yml:51`
                                                                              Pinned-Dependencies   

    [#121](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/121) Scorecard:            `tests.yml:47`
                                                                              Pinned-Dependencies   

    [#112](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/112) Scorecard:            `tests.yml:75`
                                                                              Pinned-Dependencies   

    [#111](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/111) Scorecard:            `tests.yml:74`
                                                                              Pinned-Dependencies   

    [#110](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/110) Scorecard:            `tests.yml:64`
                                                                              Pinned-Dependencies   

    [#107](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/107) Scorecard:            `scorecard.yml:76`
                                                                              Pinned-Dependencies   

    [#106](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/106) Scorecard:            `osv-scanner.yml:43`
                                                                              Pinned-Dependencies   

    [#105](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/105) Scorecard:            `osv-scanner.yml:32`
                                                                              Pinned-Dependencies   

    [#104](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/104) Scorecard:            `osv-scanner.yml:30`
                                                                              Pinned-Dependencies   

    [#103](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/103) Scorecard:            `codeql.yml:97`
                                                                              Pinned-Dependencies   

    [#102](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/102) Scorecard:            `codeql.yml:68`
                                                                              Pinned-Dependencies   

    [#101](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/101) Scorecard:            `codeql.yml:58`
                                                                              Pinned-Dependencies   

    [#100](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/100) Scorecard:            `bandit.yml:32`
                                                                              Pinned-Dependencies   
  ----------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 5. Warning and Low alerts

  ----------------------------------------------------------------------------------------------------------------------------------
  Severity                                                                               Alert Advisory / check     Reported issue
  ---------------- --------------------------------------------------------------------------- -------------------- ----------------
  Warning              [#56](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/56) CVE-2026-128066      Pillow memory
                                                                                                                    DoS in TIFF/EXIF
                                                                                                                    IFD parsing via
                                                                                                                    overlapping tag
                                                                                                                    data

  Low                [#117](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning/117) Scorecard:           No file
                                                                                               CII-Best-Practices   associated
  ----------------------------------------------------------------------------------------------------------------------------------

------------------------------------------------------------------------

## 6. Static review of `main`

### 6.1 Repository snapshot

GitHub repository metadata returned:

-   Default branch: `main`
-   Repository is public and not archived.
-   Last push shown by repository metadata: `2027-01-02T10:07:27Z`.
-   Recursive Git tree: **1,166 entries**, **1,107 blobs**,
    `truncated=false`.
-   The tree includes Python inference/training code, `realesrgan/exec`,
    video processing modules, Rust coordinator prototype, Cloudflare
    analyzer, docs, CI workflows, tests, and a large `Comparison/`
    output tree.

The repository contains many generated comparison images/logs. Those are
useful evidence artifacts, but they are not source code and should not
be counted as reviewed executable modules.

### 6.2 Findings

#### \[High\] Dependency declarations are not reproducible across install paths

Evidence: - `requirements.txt` declares `Pillow>=10.3.0`,
`torch>=2.4.0`, `torchvision>=0.19.0`, and `safetensors>=0.4.5`. -
`cog.yaml` pins `Pillow==10.2.0`, `torch==2.1.2`, `torchvision==0.16.2`,
and `safetensors==0.4.3`. - `setup.py` reads every line of
`requirements.txt` using `line.replace('\n', '')`, then passes that raw
list into `install_requires`.

Impact: - The Cog image can install a dependency set older than the
current project declaration and older than versions implicated by the
supplied alerts. - The raw requirements parser does not visibly filter
blank lines, comments, or inline comments before passing entries to
setuptools. This should be verified by running `python -m build` /
`pip install -e .` in a clean environment; it is a packaging correctness
risk. - Open lower bounds allow future resolver changes to alter
environments without a repository change.

Recommended action: 1. Establish one canonical dependency source and
make Cog/packaging consume it or explicitly document the intentional
divergence. 2. Parse requirements safely (e.g. filter blank/comment
lines and normalize inline comments/markers correctly) rather than
passing raw file lines. 3. Use a tested constraints/lock strategy for CI
and deploy targets. Do not pin arbitrary versions until advisory fixed
ranges and Python/platform compatibility are verified.

#### \[High\] Pillow exposure surface is broader than the current image-reader comments imply

Evidence: - `inference_realesrgan.py` uses OpenCV first, then Pillow for
fallback formats and CMYK inspection/conversion. -
`_read_image_pillow()` calls `Image.open()` and converts
palette/bilevel/CMYK modes. - `realesrgan/io_safe.py` uses Pillow to
reopen/inspect output files and as a fallback encoder/decoder. -
Training and utility paths also import Pillow-related functionality.

Impact: - "OpenCV first" does not remove Pillow from the attack surface.
Pillow is used for fallback decoding, mode inspection, output
validation, and encoding. - The alert set includes image parsers, fonts,
EPS/Ghostscript, PDF, TIFF, GIF, BMP, TGA, and WMF/EMF. Whether each
path is reachable depends on supported input formats, runtime platform,
and how untrusted files are supplied. - A dependency alert alone does
not prove remote exploitability in this project.

Recommended action: 1. Verify fixed versions for every unique Pillow
advisory from OSV/GHSA and select a compatible Pillow release. 2.
Upgrade and lock Pillow in all installation surfaces, including Cog and
CI. 3. Add tests for malformed/oversized image inputs and confirm
decompression-bomb handling is preserved in every Pillow code path. 4.
Consider narrowing accepted formats in untrusted-input services; avoid
enabling EPS/PS/Ghostscript paths unless required.

#### \[High\] `ws` dependency alerts need a package-origin trace

Evidence: - Four High alerts are attached to `package-lock.json`. -
`package.json` only directly declares `wrangler` as a development
dependency (`4.177.0`).

Impact: - The vulnerable `ws` package may be transitive through Wrangler
or another transitive package. The alert does not show whether it is
reachable in production or only during local/build/deploy tooling. - The
lockfile must be examined for exact `ws` version and dependency parent
chain before deciding the remediation.

Recommended action: 1. Inspect `npm ls ws` and `npm explain ws`. 2.
Update the introducing parent package to a version that resolves to a
fixed `ws`. 3. Regenerate `package-lock.json` with the intended Node/npm
versions and verify the lock diff. 4. If only a development dependency,
record that fact; do not dismiss the advisory solely on that basis.

#### \[Medium\] CI test workflow is manual-only

Evidence: - `.github/workflows/tests.yml` contains only
`workflow_dispatch`. - Its header says push/pull-request triggers are
temporarily disabled. - It includes a broad matrix (Python 3.10--3.14),
real-model smoke tests, ONNX, video, execution-coordinator and JAX
checks.

Impact: - A large test suite exists, but routine pushes and PRs do not
automatically execute this workflow. - This weakens regression
detection, especially while the dependency tree and execution engine are
changing quickly.

Recommended action: - Re-enable `push` and `pull_request` after
confirming runtime/cost constraints, or split into a fast PR smoke suite
and a scheduled/manual heavyweight suite.

#### \[Medium\] GitHub Actions pinning is inconsistent

Evidence: - Scorecard workflow pins several actions to full commit
SHAs. - Other workflows use version tags such as `actions/checkout@v4`,
`actions/cache@v4`, `github/codeql-action/upload-sarif@v3`,
`shundor/python-bandit-scan` (one Bandit action is SHA-pinned), and
Jekyll Pages actions at tags. - Some `Pinned-Dependencies` alerts map to
these workflow files.

Impact: - Mutable tags can change their referenced code. Full commit-SHA
pinning gives stronger supply-chain integrity. - Scorecard's
pinned-dependency warnings should be reviewed line-by-line; not every
dependency string is an executable GitHub Action.

Recommended action: - Pin third-party actions to verified full commit
SHAs and retain readable version comments. - Automate update PRs
(Dependabot or Renovate) so pinning does not turn into stale
dependencies.

#### \[Medium\] Workflow permissions are not uniformly explicit/minimal

Evidence: - `tests.yml` explicitly grants `contents: read`. -
`scorecard.yml` sets top-level `permissions: read-all` and narrows the
analysis job to `security-events: write` and `id-token: write`. -
`osv-scanner.yml`, `codeql.yml`, and `bandit.yml` request permissions
needed for SARIF upload and checkout, including
`security-events: write`; some also request `actions: read` or
`packages: read`.

Impact: - The supplied Scorecard Token-Permissions alerts may be based
on workflow-specific findings or scan state that differs from the
current fetched source. The visible YAML does show explicit permission
blocks in several workflows, so do not blindly add broader
permissions. - Review each alert's evidence and compare it with the
current branch file and line numbers.

Recommended action: - Set a restrictive workflow-level default
(`permissions: read-all` or `contents: read` as appropriate), then grant
only job-level permissions required by the upload/deploy step. - Do not
grant `write-all`. - For public repository Scorecard Branch-Protection
findings, configure actual branch protection/rulesets in repository
settings; changing workflow YAML alone will not satisfy that check.

#### \[Medium\] Training dataset retry logic can index past the end

Evidence: - `realesrgan/data/realesrgan_dataset.py` uses
`random.randint(0, self.__len__())` when changing to another file after
an I/O error. - Python's `random.randint(a, b)` includes both endpoints.

Impact: - It can choose `len(self.paths)`, which is not a valid index. -
If all read retries fail, the code may proceed to decode `img_bytes`
without a guaranteed successful assignment.

Recommended action: - Use a bounded index range (`0` through
`len(self.paths)-1`) or `random.randrange(len(self.paths))`. - After
retry exhaustion, raise a clear exception containing the failing path
and chained I/O error rather than continuing with an undefined/stale
buffer. - Add tests for first-read failure, repeated failure, and a
one-item dataset.

#### \[Medium\] Video input handling has metadata assumptions in the legacy path

Evidence: - `inference_realesrgan_video.py` directly indexes
`video_streams[0]['nb_frames']`. - Many valid media containers/codecs
omit `nb_frames` or report it as `"N/A"`. - The same module opens the
first image with Pillow without a context manager in the folder path.

Impact: - Some otherwise decodable video files may fail before
processing because frame count metadata is absent/non-numeric. - The
first image handle may remain open longer than necessary.

Recommended action: - Treat `nb_frames` as optional; count frames while
decoding or use a bounded probe strategy. - Use `with Image.open(...)`
for the initial frame-size probe. - Add tests using videos with
missing/unknown frame-count metadata.

#### \[Low\] `setup.py` retains upstream metadata that does not fully describe this fork

Evidence: - Package metadata still describes Real-ESRGAN, upstream
author/email, and upstream project URL, while the repo name and product
surface have expanded substantially. - `python_requires` is
`>=3.10,<3.15`; classifiers list 3.10--3.14.

Impact: - Package index metadata may misattribute the project or confuse
users about maintenance/support ownership. - This is a
publishing/identity issue, not a runtime vulnerability.

Recommended action: - Confirm whether the package is intentionally
published as a Real-ESRGAN compatibility distribution. If not, update
name, description, authorship/credits, project URL, and classifiers
while preserving upstream attribution and license obligations.

### 6.3 Positive engineering signals

-   `realesrgan/io_safe.py` implements transactional image output:
    temporary file in the destination directory, decode/geometry
    validation, and `os.replace()` publication.
-   `realesrgan/universal_loader.py` distinguishes ONNX/ORT,
    safetensors, NumPy archives, and PyTorch checkpoint containers using
    file signatures rather than trusting extensions.
-   `SECURITY.md` clearly warns that checkpoints are untrusted, that
    fallback full unpickling can execute code, and that URL downloads
    are not checksum-verified.
-   `inference_realesrgan_video.py` replaced metadata `eval()` with
    numeric parsing and uses list-form subprocess arguments rather than
    shell interpolation.
-   `realesrgan/video_engine.py` explicitly documents limitations around
    VFR timestamps, audio, subtitles, color metadata, and temporal
    consistency instead of claiming these are solved.
-   `realesrgan/exec/contracts.py` separates metadata contracts from
    execution, and the execution modules record selected paths and
    fallback reasons.
-   `tests.yml` contains substantial real-model and subsystem tests,
    even though it is not currently triggered automatically.

------------------------------------------------------------------------

## 7. Prioritized remediation plan

### P0 --- Resolve dependency risk and installation inconsistency

-   [ ] Confirm exact installed/locked Pillow versions for each
    environment.
-   [ ] Verify fixed-version ranges for all unique Pillow CVEs in this
    alert set.
-   [ ] Upgrade Pillow consistently across `requirements.txt`, Cog,
    packaging, and CI.
-   [ ] Trace `ws` via `npm explain ws`; update the introducing
    dependency and regenerate the lockfile.
-   [ ] Re-run OSV-Scanner after lockfiles and dependency manifests are
    updated.

### P1 --- Restore reliable CI and supply-chain controls

-   [ ] Re-enable a lightweight PR/push test workflow.
-   [ ] Keep expensive real-model/video tests in scheduled/manual jobs
    if necessary.
-   [ ] Pin third-party Actions to full commit SHAs.
-   [ ] Audit job-level `GITHUB_TOKEN` permissions and resolve Scorecard
    Token-Permissions findings against current line-level evidence.
-   [ ] Configure branch protection/rulesets for `main`.

### P2 --- Fix code-level correctness issues

-   [ ] Fix the inclusive `randint()` upper bound in the training
    dataset retry path.
-   [ ] Raise explicitly after exhausted dataset read retries.
-   [ ] Handle missing/non-numeric video `nb_frames`.
-   [ ] Close Pillow image handles with context managers in the legacy
    video reader.
-   [ ] Add regression tests for each edge case.

### P3 --- Packaging and maintainability

-   [ ] Validate `setup.py` dependency parsing with a clean
    build/install.
-   [ ] Align Cog dependency versions with the supported project matrix.
-   [ ] Review package metadata and supported-version declarations.
-   [ ] Separate generated comparison artifacts from source/test assets
    if repository size and clone cost become problematic.

------------------------------------------------------------------------

## 8. Verification commands

Run these in a clean environment after making changes:

``` bash
# Python dependency resolution and package metadata
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
python -m pip check

# Verify exact Pillow version
python -c "import PIL; print(PIL.__version__)"

# Node dependency provenance
npm ci
npm ls ws
npm explain ws

# Security scan
osv-scanner scan source -r .

# Core tests (adapt to the repository's supported test entry points)
python -m pytest "ESR Test" -q
```

Do not treat a clean `pip check` or OSV scan as proof that all runtime
paths are safe. They validate dependency consistency and known advisory
matches, not application-level reachability or exploitability.

------------------------------------------------------------------------

## 9. Review limitations

-   The 81 alert records were assembled from the user's pasted alert
    output and the earlier alert inventory in this conversation.
    GitHub's alert API was not independently exported in this review.
-   The recursive `main` tree was fetched and enumerated. A selected set
    of high-impact source, packaging, dependency, and workflow files was
    read. This is not a full line-by-line review of every source file,
    test, notebook, generated artifact, or binary.
-   No tests were executed against a cloned working tree.
-   No CVE fixed-version claims are made here. Each advisory's
    authoritative affected/fixed range must be checked before selecting
    an upgrade.
-   No files or repository settings were changed.

## 10. References

-   [Repository ---
    main](https://github.com/Hanzet22/HG-ESR-NET/tree/main)
-   [Code Scanning
    alerts](https://github.com/Hanzet22/HG-ESR-NET/security/code-scanning)
-   [Security
    policy](https://github.com/Hanzet22/HG-ESR-NET/blob/main/SECURITY.md)
-   [Requirements](https://github.com/Hanzet22/HG-ESR-NET/blob/main/requirements.txt)
-   [Cog build
    configuration](https://github.com/Hanzet22/HG-ESR-NET/blob/main/cog.yaml)
-   [Tests
    workflow](https://github.com/Hanzet22/HG-ESR-NET/blob/main/.github/workflows/tests.yml)
-   [Training
    dataset](https://github.com/Hanzet22/HG-ESR-NET/blob/main/realesrgan/data/realesrgan_dataset.py)
-   [Legacy video
    inference](https://github.com/Hanzet22/HG-ESR-NET/blob/main/inference_realesrgan_video.py)