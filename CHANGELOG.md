# Changelog

## [0.1.0] - 2026-11-22

- Initial release of `pi-strata-harness`:
  - Telemetry-driven adaptive `subagent` scheduler polling Strata `/v1/status`, `/metrics`, and `/proc/meminfo` with RAM-floor parent-cache guard and `nice +10` CPU QoS.
  - Prefix-invariant ingestion-time `tool_result` observation offload with high-signal middle-line extraction (`0x...` offsets, errors, endpoints) and `codemode` passthrough.
  - Provider-agnostic one-shot `strata_checkpoint: false` (`ckpt=0`) compaction with deterministic `<read-files>`, `<modified-files>`, `<recent-commands>`, `<technical-anchors>`, and `.pi/continuity.md` persistence.
  - `/handoff` and `/context-status` (`/strata-harness`) commands plus built-in `scout`, `analyst`, `reviewer`, `worker` profiles and `/recon`, `/implement`, `/review` prompts.
