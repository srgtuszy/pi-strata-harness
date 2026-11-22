import assert from "node:assert/strict";
import * as fs from "node:fs";
import * as os from "node:os";
import * as path from "node:path";
import { performance } from "node:perf_hooks";
import { describe, it } from "node:test";
import type { Message } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import strataHarnessExtension from "../extensions/index.ts";
import {
	appendDeterministicLedgerBlocks,
	buildCompactionPrompts,
	extractDeterministicLedger,
	persistContinuityBrief,
} from "../src/compaction.ts";
import { ensurePiGitignore, offloadLargeObservation, shouldInspectToolForOffload } from "../src/offload.ts";
import {
	computeSubagentBudget,
	isPrivateOrLoopbackUrl,
	readLinuxMemInfo,
	type StrataTelemetry,
	stripReasoningScratchpads,
} from "../src/telemetry.ts";

function mockTelemetry(overrides: Partial<StrataTelemetry> = {}): StrataTelemetry {
	return {
		reachable: true,
		isStrata: true,
		baseUrl: "http://127.0.0.1:8080",
		model: "qwen3.8-flash-next-iq3_s",
		loaded: true,
		maxContext: 131072,
		servingSlots: 3,
		inFlight: 0,
		queued: 0,
		phase: null,
		convCacheMib: 8192,
		convCacheSlots: 4,
		convCacheMinFreeMib: 2560,
		convParkedCount: 1,
		convRefusedRamFloor: 0,
		hostFreeRamMib: 28_000,
		hostTotalRamMib: 63_370,
		...overrides,
	};
}

describe("pi-strata-harness", () => {
	it("skips nested codemode calls and non-noisy tools during observation offload", () => {
		assert.equal(shouldInspectToolForOffload("bash", undefined), true);
		assert.equal(shouldInspectToolForOffload("mcp__telemetry__dump", undefined), true);
		assert.equal(shouldInspectToolForOffload("bash", "codemode_call_1"), false);
		assert.equal(shouldInspectToolForOffload("read", undefined), false);
		assert.equal(shouldInspectToolForOffload("edit", undefined), false);
	});

	it("offloads >20KB tool output at ingestion time while preserving head, tail, and high-signal middle anchors", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-strata-test-"));
		try {
			const head = "HEADER_LINE\n".repeat(700);
			const middle = `${"noise line\n".repeat(800)}FATAL ERROR at 0x004012a0 connecting to http://127.0.0.1:8082/api\n${"more noise\n".repeat(800)}`;
			const tail = "TAIL_MARKER_END\n".repeat(400);
			const huge = head + middle + tail;

			const res = offloadLargeObservation(huge, {
				cwd: tmpDir,
				toolName: "bash",
				toolCallId: "call_abc123",
				maxChars: 20_000,
			});

			assert.equal(res.offloaded, true);
			assert.ok(res.savedPath && fs.existsSync(res.savedPath));
			assert.equal(fs.readFileSync(res.savedPath!, "utf8"), huge);
			assert.ok(res.text.includes("HEADER_LINE"));
			assert.ok(res.text.includes("0x004012a0"));
			assert.ok(res.text.includes("TAIL_MARKER_END"));
			assert.ok(res.text.length < huge.length * 0.65);
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("clamps parallel subagents to Strata serving slots and throttles to 1 when RAM approaches parking floor", () => {
		// Healthy 28 GiB free RAM, 3 serving slots, 4 tasks requested -> clamps to 3 slots
		const healthy = computeSubagentBudget({
			requestedConcurrency: 4,
			taskCount: 4,
			parentContextTokens: 65_000,
			telemetry: mockTelemetry({ servingSlots: 3, hostFreeRamMib: 28_000 }),
		});
		assert.equal(healthy.effectiveConcurrency, 3);
		assert.equal(healthy.throttled, true);
		assert.match(healthy.reason ?? "", /engine serving slots=3/);

		// Tight 4.2 GiB free RAM (e.g. cargo test + bench spike) with 65K parent (~953 MiB snapshot) + 2560 MiB floor -> throttles to 1
		const tightRam = computeSubagentBudget({
			requestedConcurrency: 3,
			taskCount: 3,
			parentContextTokens: 65_000,
			telemetry: mockTelemetry({ servingSlots: 3, hostFreeRamMib: 4200 }),
		});
		assert.equal(tightRam.effectiveConcurrency, 1);
		assert.equal(tightRam.throttled, true);
		assert.match(tightRam.reason ?? "", /parking floor/);
	});

	it("parses Linux /proc/meminfo accurately", () => {
		const sample = [
			"MemTotal:       64891604 kB",
			"MemFree:        12000000 kB",
			"MemAvailable:   30720000 kB",
		].join("\n");
		const parsed = readLinuxMemInfo(sample);
		assert.equal(parsed.availableMib, 30_000);
		assert.equal(parsed.totalMib, Math.round(64891604 / 1024));
	});

	it("extracts cumulative files, recent bash commands, and runtime/artifact anchors into continuity brief", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-strata-comp-"));
		try {
			const messages = [
				{
					role: "user",
					content:
						"Check worker.log at 0x0012af40 on localhost:9090 and 127.0.0.1:8082 using /opt/models/qwen-iq3_s.gguf",
					timestamp: 1,
				},
				{
					role: "assistant",
					content: [
						{
							type: "text",
							text: "Inspecting `/etc/strata/runtime.toml` and worker.log...",
						},
						{ type: "toolCall", id: "1", name: "read", arguments: { path: "src/scheduler.ts" } },
						{ type: "toolCall", id: "2", name: "edit", arguments: { path: "scripts/bench.sh" } },
						{
							type: "toolCall",
							id: "3",
							name: "bash",
							arguments: {
								command: "cargo test --release --manifest-path /opt/workspace/Cargo.toml && ./scripts/bench.sh --trace /var/log/strata/trace.jsonl",
							},
						},
					],
					api: "openai-completions",
					provider: "llama-cpp",
					model: "qwen3.8-flash-next-iq3_s",
					usage: {
						input: 100,
						output: 50,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 150,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "toolUse",
					timestamp: 2,
				},
				{
					role: "toolResult",
					toolCallId: "3",
					toolName: "bash",
					content: [
						{
							type: "text",
							text: `Loaded metrics from /run/strata/engine.sock at fault 0x0040a1b0\n${"x".repeat(10_000)}\nSaved sqlite dump to /var/tmp/session_state.db`,
						},
					],
					isError: false,
					timestamp: 3,
				},
			] as unknown as Message[];

			const t0 = performance.now();
			const ledger = extractDeterministicLedger({
				llmMessages: messages,
				fileOps: { read: ["README.md"], edited: ["src/config.ts"] },
				previousDetails: { readFiles: ["docs/OLD.md", "scripts/bench.sh"], modifiedFiles: ["src/init.ts"] },
			});
			const elapsedMs = performance.now() - t0;
			assert.ok(elapsedMs < 5, `Anchor scanning took ${elapsedMs.toFixed(2)}ms`);

			assert.deepEqual(ledger.modifiedFiles, ["src/init.ts", "src/config.ts", "scripts/bench.sh"]);
			assert.ok(ledger.readFiles.includes("docs/OLD.md"));
			assert.ok(ledger.readFiles.includes("src/scheduler.ts"));
			// Modified file is deduplicated out of readFiles
			assert.equal(ledger.readFiles.includes("scripts/bench.sh"), false);
			assert.ok(
				ledger.recentCommands.includes(
					"cargo test --release --manifest-path /opt/workspace/Cargo.toml && ./scripts/bench.sh --trace /var/log/strata/trace.jsonl",
				),
			);
			assert.ok(ledger.technicalAnchors.includes("0x0012af40"));
			assert.ok(ledger.technicalAnchors.includes("localhost:9090"));
			assert.ok(ledger.technicalAnchors.includes("127.0.0.1:8082"));
			assert.ok(ledger.technicalAnchors.includes("worker.log"));
			// Leading '/' in absolute paths is preserved across user text, backticked assistant text, bash commands, and toolResult snippets
			assert.ok(ledger.technicalAnchors.includes("/opt/models/qwen-iq3_s.gguf"));
			assert.ok(ledger.technicalAnchors.includes("/etc/strata/runtime.toml"));
			assert.ok(ledger.technicalAnchors.includes("/opt/workspace/Cargo.toml"));
			assert.ok(ledger.technicalAnchors.includes("/var/log/strata/trace.jsonl"));
			assert.ok(ledger.technicalAnchors.includes("/run/strata/engine.sock"));
			assert.ok(ledger.technicalAnchors.includes("0x0040a1b0"));
			assert.ok(ledger.technicalAnchors.includes("/var/tmp/session_state.db"));

			const rawModelReply = `<think>thinking...</think><scratchpad>verifying paths...</scratchpad>\n## Goal\nOptimize MoE slot scheduling`;
			const cleaned = stripReasoningScratchpads(rawModelReply);
			assert.equal(cleaned, "## Goal\nOptimize MoE slot scheduling");

			const finalSummary = appendDeterministicLedgerBlocks(cleaned, ledger);
			assert.ok(finalSummary.includes("<modified-files>\nsrc/init.ts"));
			assert.ok(finalSummary.includes("<technical-anchors>"));

			const briefPath = persistContinuityBrief(tmpDir, "01a2027a-test", finalSummary);
			assert.ok(briefPath && fs.existsSync(briefPath));
			assert.equal(fs.readFileSync(path.join(tmpDir, ".pi", ".gitignore"), "utf8"), "scratch/\ncontinuity.md\n");
			const prompts = buildCompactionPrompts({ conversationText: "[User]: hi", isSplitTurn: true });
			assert.ok(prompts.userPrompt.includes("mid-turn"));
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("creates and updates .pi/.gitignore idempotently without clobbering existing rules", () => {
		const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "pi-strata-gitignore-"));
		try {
			// 1. Fresh creation via offloadLargeObservation
			offloadLargeObservation("A".repeat(25_000), {
				cwd: tmpDir,
				toolName: "bash",
				toolCallId: "call_gitignore",
				maxChars: 20_000,
			});
			const gitignorePath = path.join(tmpDir, ".pi", ".gitignore");
			assert.equal(fs.readFileSync(gitignorePath, "utf8"), "scratch/\ncontinuity.md\n");

			// 2. Repeated calls are strictly idempotent
			ensurePiGitignore(tmpDir);
			persistContinuityBrief(tmpDir, "sess-1", "## Goal\nIdempotent");
			assert.equal(fs.readFileSync(gitignorePath, "utf8"), "scratch/\ncontinuity.md\n");

			// 3. Existing custom .pi/.gitignore without trailing newline keeps custom lines and appends only missing entries
			fs.writeFileSync(gitignorePath, "# project rules\nsettings.local.json\nscratch/", "utf8");
			ensurePiGitignore(tmpDir);
			assert.equal(fs.readFileSync(gitignorePath, "utf8"), "# project rules\nsettings.local.json\nscratch/\ncontinuity.md\n");
		} finally {
			fs.rmSync(tmpDir, { recursive: true, force: true });
		}
	});

	it("guards subagent tool registration inside child subagents unless explicitly enabled", () => {
		const prevSubagent = process.env.PI_STRATA_SUBAGENT;
		const prevAllowNested = process.env.PI_STRATA_ALLOW_NESTED_SUBAGENTS;

		const countRegisteredTools = (): string[] => {
			const tools: string[] = [];
			const mockPi = {
				on() {
					return () => {};
				},
				registerCommand() {},
				registerTool(tool: { name: string }) {
					tools.push(tool.name);
				},
			} as unknown as ExtensionAPI;
			strataHarnessExtension(mockPi);
			return tools;
		};

		try {
			delete process.env.PI_STRATA_SUBAGENT;
			delete process.env.PI_STRATA_ALLOW_NESTED_SUBAGENTS;
			assert.deepEqual(countRegisteredTools(), ["subagent"]);

			process.env.PI_STRATA_SUBAGENT = "1";
			assert.deepEqual(countRegisteredTools(), []);

			process.env.PI_STRATA_ALLOW_NESTED_SUBAGENTS = "1";
			assert.deepEqual(countRegisteredTools(), ["subagent"]);
		} finally {
			if (prevSubagent === undefined) delete process.env.PI_STRATA_SUBAGENT;
			else process.env.PI_STRATA_SUBAGENT = prevSubagent;
			if (prevAllowNested === undefined) delete process.env.PI_STRATA_ALLOW_NESTED_SUBAGENTS;
			else process.env.PI_STRATA_ALLOW_NESTED_SUBAGENTS = prevAllowNested;
		}
	});

	it("recognizes loopback, RFC1918 LAN, and Tailscale CGNAT/.ts.net URLs while rejecting public cloud endpoints", () => {
		assert.equal(isPrivateOrLoopbackUrl("http://127.0.0.1:8080/v1"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://localhost:8080"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://[::1]:8080/v1"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://192.168.1.50:8080/v1"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://10.0.4.12:8080"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://172.20.0.5:8080"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://100.64.0.1:8080/v1"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://100.101.102.103:8080/v1"), true);
		assert.equal(isPrivateOrLoopbackUrl("https://workstation.tail1234.ts.net:8080/v1"), true);
		assert.equal(isPrivateOrLoopbackUrl("http://workstation:8080/v1"), true);

		assert.equal(isPrivateOrLoopbackUrl(undefined), false);
		assert.equal(isPrivateOrLoopbackUrl(""), false);
		assert.equal(isPrivateOrLoopbackUrl("https://api.openai.com/v1"), false);
		assert.equal(isPrivateOrLoopbackUrl("https://api.anthropic.com"), false);
		assert.equal(isPrivateOrLoopbackUrl("https://172.67.10.20/v1"), false);
		assert.equal(isPrivateOrLoopbackUrl("https://100.128.0.1/v1"), false);
	});
});
