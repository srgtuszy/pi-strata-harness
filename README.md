# pi-strata-harness

**Hardware-aware context compression, prefix-invariant observation offload, and telemetry-scheduled parallel subagents for [Pi](https://pi.dev) running on local [Strata](https://github.com/Niko1221/Strata) / hybrid MoE + recurrent inference engines.**

---

## Why `pi-strata-harness` Exists

Most coding-agent context extensions (`pi-dcp`, sliding-window pruners, static cloud subagent wrappers) were built for stateless cloud APIs and trigger severe performance cliffs on local hybrid MoE + recurrent engines (such as **Qwen3.8-Flash-Next** on **Strata**):

1. **Mid-sequence pruning breaks recurrent/KV prefix reuse:** Mutating an old tool result at token `15,000` invalidates tokens `15,000..N`, turning a `0.6s` cached turn into a `35–45s` cold re-prefill.
2. **One-shot compactions pollute RAM conversation caches:** Pi's native compaction calls bypass `before_provider_request`, and Strata ignores `cache_prompt: false` — only `"strata_checkpoint": false` (`ckpt=0`) skips allocating a dead 60K+ conversation checkpoint.
3. **Blind parallel subagent swarms cause OOMs & CPU starvation:** Static `MAX_CONCURRENCY = 4` ignores active engine batch slots (`--parallel`), Strata's `conversation_cache_min_free_mib` RAM parking floor, duplicate MCP stdio server startups, and 8-core AVX-512 MoE CPU thread contention.

## Key Features

- **Closed-Loop Hardware Telemetry Scheduler (`subagent` tool):** Polls `GET /v1/status`, `GET /metrics`, and `/proc/meminfo` before each parallel subagent wave. Auto-clamps concurrency to active batch slots and throttles down when host RAM approaches Strata's conversation-parking floor (`ram_floor`), while spawning child subagents at `nice +10` + `--no-mcp` with role-tiered `--thinking` (`low` / `medium` / `high`).
- **Append-Only Ingestion Observation Offload (`tool_result`):** Caps `>20 KB` `bash` and MCP outputs *before* persistence (extracting head + high-signal error/hex/URL anchors + tail, saving raw output to `.pi/scratch/tool-outputs/`), preserving **98–99% prefix-cache hit rates** while skipping nested `codemode` calls.
- **Provider-Agnostic `ckpt=0` Compaction + Deterministic Artifact Ledger (`session_before_compact`):** Works seamlessly with `pi-llama-cpp`, `pi-strata`, or `builtin:llama.cpp`. Sends one-shot summaries with `strata_checkpoint: false` + `reasoning_effort: "low"`, combines an 8-section `<scratchpad>` summary with machine-extracted `<read-files>`, `<modified-files>`, `<recent-commands>`, and `<technical-anchors>`, and writes `.pi/continuity.md`.
- **Interactive Commands & Slash Workflows:**
  - `/context-status` (alias `/strata-harness`): Live Pi context projection + Strata prefix reuse %, batch slots, parked conversations, and free RAM/VRAM.
  - `/handoff <goal>`: Cache-safe `ckpt=0` distillation into a fresh 0-token child session.
  - `/recon`, `/implement`, `/review`: Local-GPU orchestration prompt templates (`codemode` parallel I/O $\rightarrow$ `2–3` co-read `scout`/`analyst` subagents $\rightarrow$ sequential `worker` $\rightarrow$ `reviewer` chains).

## Install

```bash
# From npm (pi.dev/packages)
pi install npm:pi-strata-harness

# From GitHub
pi install git:github.com/srgtuszy/pi-strata-harness

# Or from a local checkout
pi install /path/to/pi-strata-harness
```

## Recommended Strata Launch Flags (32 GB GPU + 64 GB RAM)

Run Strata in an isolated user unit with `--resident-experts` (avoids duplicating GPU-cached experts in host RAM, freeing ~20+ GiB RAM for external tools), `--parallel 3`, and an 8 GiB conversation cache:

```bash
systemd-run --user --unit=strata-serve \
  --service-type=oneshot --remain-after-exit \
  --property=OOMPolicy=continue --property=KillMode=control-group \
  strata launch --preset "IQ3_S 128K" \
    --parallel 3 \
    --set resident-experts=on \
    --set conversation-cache-mib=8192 \
    --save-preset "IQ3_S 128K" \
    --no-tui --yes
```

## Development

```bash
npm run check
```

## License

MIT
