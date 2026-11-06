# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

EVHost is a pre-publication research release. Only the latest 0.1.x release receives security fixes; older or unpublished development snapshots are not supported.

## Reporting a Vulnerability

If you discover a security vulnerability in EVHost, please report it privately by email to **hushengxinovo@student.pumc.edu.cn**. Please do not open a public GitHub issue for security reports.

When reporting, please include:

- A description of the issue and its potential impact.
- The steps, commands, or input files needed to reproduce it.
- The affected files, scripts, or release artifacts, and the EVHost version or commit.
- A suggested fix or mitigation, if you have one.

### What to Expect

EVHost is a maintainer-run academic project without a dedicated security team, so handling is best effort and no service-level agreement is offered:

- We aim to acknowledge reports within 14 days.
- Confirmed issues will be prioritized for a fix in a patch release of the supported 0.1.x line.
- Coordinated disclosure is appreciated: please allow time for a fix and release before public discussion.

## Handling Model Weights and Data Files

Safe operation of this research tool depends on the provenance of the files it loads:

- PyTorch checkpoints are executable serialization. Only load checkpoints from trusted sources, and verify the published SHA-256 of `models/evhost_best.pt` after download. This is the same warning given in `scripts/predict_host.py`.
- Input archives are loaded without pickle support. Use `.npz` embedding and feature files from trusted sources, and do not enable pickle loading for untrusted data.
- Do not commit private datasets, checkpoints, generated outputs, or credentials (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Scope

Security issues in EVHost's own code and release artifacts, including the published checkpoint, are in scope. Vulnerabilities in third-party dependencies such as PyTorch or Evo2 should be reported to the relevant upstream project; please also notify us if they affect EVHost's documented workflows.
