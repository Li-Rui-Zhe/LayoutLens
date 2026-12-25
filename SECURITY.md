# Security Policy

## Report a vulnerability

Keep vulnerability details private until the maintainer has had a chance to investigate and coordinate a fix with you.

1. Sign in to GitHub and [submit a private vulnerability report](https://github.com/Li-Rui-Zhe/LayoutLens/security/advisories/new).
2. If the form is unavailable, [request a private contact method](https://github.com/Li-Rui-Zhe/LayoutLens/issues/new?title=Security%20contact%20request). A short message such as “How can I contact the maintainer privately?” is enough. Save technical details and attachments for the private conversation.

Use [Issues](https://github.com/Li-Rui-Zhe/LayoutLens/issues) for general questions and segmentation errors, such as a missed window or a misplaced door.

## What to share privately

- The affected LayoutLens version or commit, operating system, Python version, and relevant dependency versions.
- The command or API call, the expected and observed behavior, and the potential security impact.
- Minimal steps to reproduce the issue. Use a synthetic floor plan where possible. Remove addresses, names, credentials, and private file paths from examples and logs.
- For a suspected model or download issue, include the release tag, filename, and SHA-256 digest.

## Supported versions

Security reports are welcome for the [latest release](https://github.com/Li-Rui-Zhe/LayoutLens/releases/latest) and the `main` branch. If you found the issue in an older version, include its version number and any information you have about affected releases.

## Verify model files

Use model files and checkpoints from trusted sources. Before running inference, compare the SHA-256 digest of `LayoutLens.onnx` with the digest published for the same release. If they differ, stop and report the mismatch.

### macOS

```sh
shasum -a 256 models/LayoutLens.onnx
```

### Linux

```sh
sha256sum models/LayoutLens.onnx
```

### Windows PowerShell

```powershell
Get-FileHash .\models\LayoutLens.onnx -Algorithm SHA256
```
