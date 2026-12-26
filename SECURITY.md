# Security Policy

## Scope

`gradproof` runs strictly locally over user-specified PyTorch models and training harnesses.

Note that `gradproof check pkg.module:factory` dynamically imports the specified Python module in the current process (like `pytest` or `uvicorn`). Only run `gradproof check` against trusted local code.

## Reporting a Vulnerability

Please report security issues privately via [GitHub Security Advisories](https://github.com/krishna-bairagi/gradproof/security/advisories/new).
