## What changes

<!-- Externally visible behavior, in a few sentences. Link the issue: Fixes #… -->

## Checklist

- [ ] Tests cover the new or changed behavior.
- [ ] `ruff check .`, `mypy`, and `python -m pytest -q` pass.
- [ ] Go changes: `gofmt`, `go vet ./...`, and `go test -race ./...` pass.
- [ ] Portable contract changes update `spec/v1/` and add a shared conformance fixture.
- [ ] Public APIs are documented, and `CHANGELOG.md` has an entry.

## Data, privacy, and licensing

- [ ] No datasets, private GPS traces, credentials, keys, or model weights are committed.
- [ ] No raw coordinates, raw trip/device IDs, or keys are logged or exported.
- [ ] New public-data adapters are listed in `DATA_LICENSES.md`.
