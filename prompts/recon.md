---
description: Local-GPU-optimized parallel reconnaissance (codemode I/O first, then 2-3 co-read scout/analyst subagents)
---
Investigate the following target without polluting the main session's prefix cache:

Target: $@

Follow this exact local-GPU execution hierarchy:
1. If this only needs quick parallel file/grep/shell lookups, run a single `codemode` script (`Promise.all(...)`) that filters the results in QuickJS before returning.
2. If it spans 2-3 distinct subsystems requiring multi-step exploration, call `subagent` in **parallel** mode (`tasks` array of **2 to 3** `scout` or `analyst` tasks, disjoint scopes) so Strata co-reads and batches them while keeping this main session's context compact.
3. Synthesize the returned briefs into a concise, actionable answer with clickable file references.
