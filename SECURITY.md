# Security policy

OpenTrace ML processes sensitive inputs: GPS traces, trip pseudonymization keys,
and files supplied by users (GPX, Pascal VOC XML, JSON model snapshots). Please
report security and privacy problems privately.

## Supported versions

| Version | Supported |
|---|---|
| Latest alpha on `main` (Python `0.2.x`, Go `v0.2.x-alpha`) | Yes |
| Older tags | No |

## Reporting a vulnerability

Use GitHub's [private vulnerability reporting](https://github.com/vrajpatell/opentrace-ml/security/advisories/new)
("Report a vulnerability" on the repository's Security tab). Do not open a public
issue, discussion, or pull request for a suspected vulnerability.

Include the affected version, a minimal reproduction, and the impact you expect.
Never include real GPS traces, raw trip or device identifiers, or pseudonym keys
in a report; use synthetic data.

You should receive an acknowledgement within 7 days. Confirmed issues are fixed
in a new release (published versions and tags are never overwritten) and
disclosed through a GitHub security advisory once a fix is available.

## In scope

- Leaks of raw coordinates, raw trip IDs, or keys through logs, `repr`, errors,
  exports, or aggregate outputs.
- Bypasses of the consent gate, the minimum-contributor threshold, the
  human-review export gate, or the differential-privacy accounting.
- Crashes, unbounded memory/CPU use, or code execution from untrusted GPX, XML,
  or JSON model files.

## Out of scope

- MMDetection configuration files: they are executable Python by design. Load
  only trusted configs and checkpoints.
- Re-identification risk that the documentation already states is not covered,
  such as using threshold aggregation without the differential-privacy option.
