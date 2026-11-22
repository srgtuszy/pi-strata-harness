import * as path from "node:path";
import { fileURLToPath } from "node:url";
import type { AgentMessage } from "@earendil-works/pi-agent-core";
import { type JsonObject, type Usage, uuidv7 } from "@earendil-works/pi-ai";
import type {
	ExtensionAPI,
	ExtensionCommandContext,
	SessionEntry,
	ToolResultEventResult,
} from "@earendil-works/pi-coding-agent";
import { BorderedLoader, convertToLlm, serializeConversation } from "@earendil-works/pi-coding-agent";
import {
	appendDeterministicLedgerBlocks,
	buildCompactionPrompts,
	extractDeterministicLedger,
	persistContinuityBrief,
} from "../src/compaction.ts";
import { offloadLargeObservation, shouldInspectToolForOffload } from "../src/offload.ts";
import { registerStrataSubagentTool, type SubagentDetails } from "../src/subagent.ts";
import {
	completeOneShotSummary,
	isPrivateOrLoopbackUrl,
	pollStrataTelemetry,
	stripReasoningScratchpads,
} from "../src/telemetry.ts";

const PACKAGE_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const BUILTIN_AGENTS_DIR = path.join(PACKAGE_ROOT, "agents");

const HANDOFF_SYSTEM_PROMPT = [
	"You are a precision context-transfer assistant for an autonomous software engineering agent.",
	"Output ONLY a self-contained Markdown prompt for the new thread with:",
	"1. ## Context & Decisions (exact findings, constraints, rejected dead ends)",
	"2. ## Active Files & Technical Artifacts (exact paths, symbols, ports, tmux/server state)",
	"3. ## Task (clear, actionable objective based on the user's goal).",
].join(" ");

function entryToMessage(entry: SessionEntry): AgentMessage | undefined {
	if (entry.type === "message") return entry.message;
	if (entry.type === "compaction") {
		return {
			role: "compactionSummary",
			summary: entry.summary,
			tokensBefore: entry.tokensBefore,
			timestamp: new Date(entry.timestamp).getTime(),
		};
	}
	return undefined;
}

function getActiveBranchMessages(branch: SessionEntry[]): { messages: AgentMessage[]; lastCompactionDetails?: unknown } {
	let compactionIndex = -1;
	for (let i = branch.length - 1; i >= 0; i--) {
		if (branch[i].type === "compaction") {
			compactionIndex = i;
			break;
		}
	}
	if (compactionIndex < 0) {
		return {
			messages: branch.map(entryToMessage).filter((m): m is AgentMessage => m !== undefined),
		};
	}
	const compaction = branch[compactionIndex];
	if (compaction.type !== "compaction") {
		return {
			messages: branch.map(entryToMessage).filter((m): m is AgentMessage => m !== undefined),
		};
	}
	const firstKeptIndex = branch.findIndex((e) => e.id === compaction.firstKeptEntryId);
	const sliced = [
		compaction,
		...(firstKeptIndex >= 0 ? branch.slice(firstKeptIndex, compactionIndex) : []),
		...branch.slice(compactionIndex + 1),
	];
	return {
		messages: sliced.map(entryToMessage).filter((m): m is AgentMessage => m !== undefined),
		lastCompactionDetails: compaction.details,
	};
}

async function canUseStrataOneShot(baseUrl?: string, headers?: Record<string, string>): Promise<boolean> {
	if (!baseUrl || !baseUrl.trim()) return false;
	if (isPrivateOrLoopbackUrl(baseUrl)) return true;
	const tel = await pollStrataTelemetry({ baseUrl, timeoutMs: 800, headers });
	return tel.isStrata;
}

export default function (pi: ExtensionAPI) {
	const stats = {
		offloadedCount: 0,
		offloadedCharsSaved: 0,
		compactions: 0,
		lastInputTokens: 0,
		lastCacheReadTokens: 0,
		lastTotalPromptTokens: 0,
	};

	// 1. Prefix-Invariant Ingestion Offload Guard + Subagent error propagation
	pi.on("tool_result", (event, ctx) => {
		if (event.toolName === "subagent") {
			const details = event.details as SubagentDetails | undefined;
			if (details?.isError) return { isError: true };
			return;
		}

		if (!shouldInspectToolForOffload(event.toolName, event.parentToolCallId)) return;
		if (!Array.isArray(event.content) || event.content.length !== 1 || event.content[0]?.type !== "text") return;

		const rawText = event.content[0].text;
		const outcome = offloadLargeObservation(rawText, {
			cwd: ctx.cwd,
			toolName: event.toolName,
			toolCallId: event.toolCallId,
		});
		if (!outcome.offloaded) return;

		stats.offloadedCount++;
		stats.offloadedCharsSaved += outcome.omittedChars;

		const patch: ToolResultEventResult = {
			content: [{ type: "text", text: outcome.text }],
		};

		// Keep structuredContent synchronized when present (e.g. bash output schema)
		if (
			event.structuredContent &&
			typeof event.structuredContent === "object" &&
			!Array.isArray(event.structuredContent) &&
			"output" in event.structuredContent
		) {
			patch.structuredContent = {
				...(event.structuredContent as JsonObject),
				output: outcome.text,
				truncated: true,
				...(outcome.savedPath ? { full_output_path: outcome.savedPath } : {}),
			};
		}

		return patch;
	});

	// 2. Ephemeral Subagent Checkpoint Suppression (`ckpt=0`)
	// Note: Do NOT inject `strata_prefix` globally here — sharing a pinned prefix discards
	// unparked long parent conversations when a child resumes from that boundary.
	pi.on("before_provider_request", (event) => {
		if (process.env.PI_STRATA_EPHEMERAL !== "1") return undefined;
		const payload = event.payload;
		if (!payload || typeof payload !== "object" || Array.isArray(payload)) return undefined;
		return { ...(payload as Record<string, unknown>), strata_checkpoint: false };
	});

	// 3. Real Engine Token & Prefix-Cache Hit Accounting
	pi.on("message_end", (event) => {
		if (event.message.role !== "assistant") return;
		const u = event.message.usage;
		if (!u) return;
		stats.lastInputTokens = u.input;
		stats.lastCacheReadTokens = u.cacheRead;
		stats.lastTotalPromptTokens = u.input + u.cacheRead;
	});

	// 4. Artifact-Anchored One-Shot `ckpt=0` Compaction + `.pi/continuity.md` Ledger
	pi.on("session_before_compact", async (event, ctx) => {
		const { preparation, branchEntries, customInstructions, signal } = event;
		const model = ctx.model;
		if (!model) return;

		const allMessages = [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages];
		if (allMessages.length === 0) return;

		const llmMessages = convertToLlm(allMessages);
		const conversationText = serializeConversation(llmMessages);

		// Find previous compaction details on this branch for cumulative file/anchor tracking
		let previousDetails: unknown;
		for (let i = branchEntries.length - 1; i >= 0; i--) {
			const entry = branchEntries[i];
			if (entry.type === "compaction") {
				previousDetails = entry.details;
				break;
			}
		}

		const ledger = extractDeterministicLedger({
			llmMessages,
			fileOps: preparation.fileOps,
			previousDetails,
		});

		const { systemPrompt, userPrompt } = buildCompactionPrompts({
			conversationText,
			previousSummary: preparation.previousSummary,
			customInstructions,
			isSplitTurn: preparation.isSplitTurn,
		});

		try {
			const apiKey = await ctx.modelRegistry.getApiKeyForProvider(model.provider).catch(() => undefined);
			const useDirectOneShot = await canUseStrataOneShot(model.baseUrl, model.headers);

			let summaryText = "";
			let usage: Usage | undefined;
			let strataOneShot = false;

			if (useDirectOneShot) {
				const direct = await completeOneShotSummary({
					baseUrl: model.baseUrl,
					apiKey,
					headers: model.headers,
					modelId: model.id,
					systemPrompt,
					userPrompt,
					maxTokens: 4096,
					signal,
				});
				if (direct?.text) {
					summaryText = direct.text;
					usage = direct.usage;
					strataOneShot = true;
				}
			}

			// Fallback for cloud providers or non-OpenAI transports
			if (!summaryText) {
				const fallbackRes = await ctx.modelRegistry.complete(
					model,
					{
						systemPrompt,
						messages: [{ role: "user", content: [{ type: "text", text: userPrompt }], timestamp: Date.now() }],
					},
					{
						maxTokens: 4096,
						signal,
						cacheRetention: "none",
						sessionId: uuidv7(),
					},
				);
				summaryText = stripReasoningScratchpads(
					fallbackRes.content
						.filter((c): c is { type: "text"; text: string } => c.type === "text")
						.map((c) => c.text)
						.join("\n"),
				);
				usage = fallbackRes.usage;
			}

			if (!summaryText.trim()) return;

			const fullSummary = appendDeterministicLedgerBlocks(summaryText, ledger);
			const continuityPath = persistContinuityBrief(ctx.cwd, ctx.sessionManager.getSessionId(), fullSummary);
			stats.compactions++;

			if (ctx.hasUI) {
				ctx.ui.notify(
					`pi-strata-harness: Compacted ${preparation.tokensBefore.toLocaleString()} tokens (${strataOneShot ? "ckpt=0 one-shot" : "standard"}${continuityPath ? ", saved .pi/continuity.md" : ""})`,
					"info",
				);
			}

			return {
				compaction: {
					summary: fullSummary,
					firstKeptEntryId: preparation.firstKeptEntryId,
					tokensBefore: preparation.tokensBefore,
					usage,
					details: {
						...ledger,
						strataOneShot,
						continuityPath,
					},
				},
			};
		} catch (err) {
			if (!signal.aborted && ctx.hasUI) {
				ctx.ui.notify(
					`pi-strata-harness custom compaction failed (${err instanceof Error ? err.message : String(err)}), falling back to built-in compaction`,
					"warning",
				);
			}
			return;
		}
	});

	// 5. Phase-Transition `/handoff` Command (with `ckpt=0` local cache protection)
	pi.registerCommand("handoff", {
		description: "Distill active context into a fresh 0-token session (ckpt=0 cache-safe on Strata)",
		handler: async (args, ctx) => {
			if (ctx.mode !== "tui") {
				ctx.ui.notify("/handoff requires interactive TUI mode", "error");
				return;
			}
			if (!ctx.model) {
				ctx.ui.notify("No model selected", "error");
				return;
			}
			const goal = args.trim();
			if (!goal) {
				ctx.ui.notify("Usage: /handoff <goal for new session>", "warning");
				return;
			}

			const branch = ctx.sessionManager.getBranch();
			const { messages, lastCompactionDetails } = getActiveBranchMessages(branch);
			if (messages.length === 0) {
				ctx.ui.notify("No conversation history to hand off", "warning");
				return;
			}

			const llmMessages = convertToLlm(messages);
			const conversationText = serializeConversation(llmMessages);
			const ledger = extractDeterministicLedger({ llmMessages, previousDetails: lastCompactionDetails });
			const currentSessionFile = ctx.sessionManager.getSessionFile();
			const activeModel = ctx.model;

			const generated = await ctx.ui.custom<string | null>((tui, theme, _kb, done) => {
				const loader = new BorderedLoader(tui, theme, "Generating ckpt=0 handoff brief...");
				loader.onAbort = () => done(null);

				(async () => {
					const userPrompt = `## Conversation History\n\n${conversationText}\n\n## Deterministic File Trail\nModified: ${ledger.modifiedFiles.join(", ") || "none"}\nRead: ${ledger.readFiles.slice(-25).join(", ") || "none"}\n\n## User's Goal for New Session\n\n${goal}`;
					const apiKey = await ctx.modelRegistry.getApiKeyForProvider(activeModel.provider).catch(() => undefined);
					if (await canUseStrataOneShot(activeModel.baseUrl, activeModel.headers)) {
						const direct = await completeOneShotSummary({
							baseUrl: activeModel.baseUrl,
							apiKey,
							headers: activeModel.headers,
							modelId: activeModel.id,
							systemPrompt: HANDOFF_SYSTEM_PROMPT,
							userPrompt,
							maxTokens: 4096,
							signal: loader.signal,
						}).catch(() => null);

						if (direct?.text) return direct.text;
					}

					const res = await ctx.modelRegistry.complete(
						activeModel,
						{
							systemPrompt: HANDOFF_SYSTEM_PROMPT,
							messages: [{ role: "user", content: [{ type: "text", text: userPrompt }], timestamp: Date.now() }],
						},
						{ signal: loader.signal, cacheRetention: "none", sessionId: uuidv7() },
					);
					if (res.stopReason === "aborted") return null;
					return stripReasoningScratchpads(
						res.content
							.filter((c): c is { type: "text"; text: string } => c.type === "text")
							.map((c) => c.text)
							.join("\n"),
					);
				})()
					.then(done)
					.catch(() => done(null));

				return loader;
			});

			if (!generated) {
				ctx.ui.notify("Handoff cancelled", "info");
				return;
			}

			const edited = await ctx.ui.editor("Review handoff prompt", generated);
			if (edited === undefined) {
				ctx.ui.notify("Handoff cancelled", "info");
				return;
			}

			await ctx.newSession({
				parentSession: currentSessionFile,
				withSession: async (replacementCtx) => {
					replacementCtx.ui.setEditorText(edited);
					replacementCtx.ui.notify("Fresh session ready (parent linked). Submit when ready.", "info");
				},
			});
		},
	});

	// 6. Live Engine + Context Telemetry Command (`/context-status` & `/strata-harness`)
	const statusHandler = async (_args: string, ctx: ExtensionCommandContext) => {
		const ctxUsage = ctx.getContextUsage?.();
		const tel = await pollStrataTelemetry({ baseUrl: ctx.model?.baseUrl });
		const reusePct =
			tel.lastPromptTokens && tel.lastPromptTokens > 0 && tel.lastReusedTokens !== undefined
				? `${((tel.lastReusedTokens / tel.lastPromptTokens) * 100).toFixed(1)}% (${tel.lastReusedTokens.toLocaleString()}/${tel.lastPromptTokens.toLocaleString()} tok)`
				: stats.lastTotalPromptTokens > 0
					? `${((stats.lastCacheReadTokens / stats.lastTotalPromptTokens) * 100).toFixed(1)}% (${stats.lastCacheReadTokens.toLocaleString()}/${stats.lastTotalPromptTokens.toLocaleString()} tok)`
					: "n/a";

		const lines = [
			`[pi-strata-harness]`,
			`Pi projected context : ${ctxUsage?.tokens?.toLocaleString() ?? "0"} / ${ctxUsage?.contextWindow?.toLocaleString() ?? "?"} tokens (${ctxUsage?.percent?.toFixed(1) ?? "0"}%)`,
			`Engine prefix reuse  : ${reusePct}${tel.lastDecodeTokS ? ` @ ${tel.lastDecodeTokS.toFixed(1)} tok/s` : ""}`,
			`Strata server        : ${tel.reachable ? `${tel.baseUrl} (${tel.model ?? "loaded"}, slots=${tel.servingSlots}, in_flight=${tel.inFlight})` : `unreachable (${tel.baseUrl})`}`,
			`Conversation cache   : ${tel.convCacheMib} MiB budget (${tel.convParkedCount}/${tel.convCacheSlots} parked, min_free_floor=${tel.convCacheMinFreeMib} MiB, ram_floor_refusals=${tel.convRefusedRamFloor})`,
			`Host RAM & GPU VRAM  : ${(tel.hostFreeRamMib / 1024).toFixed(1)} GiB available / ${(tel.hostTotalRamMib / 1024).toFixed(1)} GiB RAM${tel.vramUsedMib ? ` | ${(tel.vramUsedMib / 1024).toFixed(1)}/${((tel.vramTotalMib ?? 0) / 1024).toFixed(1)} GiB VRAM` : ""}`,
			`Session savings      : ${stats.offloadedCount} bloated tool output(s) offloaded (${Math.round(stats.offloadedCharsSaved / 1024)} KB saved), ${stats.compactions} ckpt=0 compaction(s)`,
		];
		ctx.ui.notify(lines.join("\n"), "info");
	};

	pi.registerCommand("context-status", {
		description: "Show live Pi context projection, Strata prefix-cache reuse, batch slots, and RAM headroom",
		handler: statusHandler,
	});
	pi.registerCommand("strata-harness", {
		description: "Alias for /context-status",
		handler: statusHandler,
	});

	// 7. Register Telemetry-Driven Subagent Tool (guarded against recursive subagent fork bombs)
	if (process.env.PI_STRATA_SUBAGENT !== "1" || process.env.PI_STRATA_ALLOW_NESTED_SUBAGENTS === "1") {
		registerStrataSubagentTool(pi, BUILTIN_AGENTS_DIR);
	}
}
