# Security Policy

## Supported Versions

Security fixes are applied to the latest release line only.

| Version | Supported          |
| ------- | ------------------ |
| 1.3.x   | :white_check_mark: |
| < 1.3   | :x:                |

## Reporting a Vulnerability

Please report vulnerabilities privately via
[GitHub Security Advisories](https://github.com/Hanzet22/HG-ESR-NET/security/advisories/new)
("Report a vulnerability") - do **not** open a public issue for anything you
believe is exploitable.

You can expect an initial response within 7 days. Once a fix is ready it will
be released as a patch version and credited in the release notes unless you
prefer to stay anonymous.

## Security-relevant behavior of this project

- **Checkpoints are untrusted input.** Model files are loaded with
  `torch.load(weights_only=True)` first; if a checkpoint requires full
  unpickling, the loader falls back with a loud warning. Only load
  checkpoints from sources you trust - full unpickling can execute arbitrary
  code. See `realesrgan/universal_loader.py`.
- **`--model_url` downloads whatever the URL serves.** Google Drive share
  links are converted to direct downloads and cached under
  `weights/from_url/`. Downloads are never checksum-verified (no published
  hashes exist for community checkpoints), so the URL is a trust decision.
- **No telemetry, no network calls** except explicit model downloads
  (`-n`/`--model_path` URL/`--model_url`) that the user initiates.
