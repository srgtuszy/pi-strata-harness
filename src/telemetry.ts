import * as fs from "node:fs";
import * as os from "node:os";
import type { Usage } from "@earendil-works/pi-ai";

export interface StrataTelemetry {
	reachable: boolean;
	isStrata: boolean;
	baseUrl: string;
	model?: string;
	loaded?: boolean;
	maxContext?: number;
	servingSlots: number;
	inFlight: number;
	queued: number;
	phase: string | null;
	expertSlots?: number;
	expertCacheMib?: number;
	arenaMib?: number;
	convCacheMib: number;
	convCacheSlots: number;
	convCacheMinFreeMib: number;
	convParkedCount: number;
	convRefusedRamFloor: number;
	lastPromptTokens?: number;
	lastReusedTokens?: number;
	lastDecodeTokS?: number;
	vramUsedMib?: number;
	vramTotalMib?: number;
	hostFreeRamMib: number;
	hostTotalRamMib: number;
}

export interface SubagentBudgetDecision {
	effectiveConcurrency: number;
	requestedConcurrency: number;
	servingSlots: number;
	hostFreeRamMib: number;
	requiredSafeRamMib: number;
	throttled: boolean;
	reason?: string;
}

export function readLinuxMemInfo(meminfoText?: string): { availableMib: number; totalMib: number } {
	try {
		const raw = meminfoText ?? fs.readFileSync("/proc/meminfo", "utf8");
		let totalKb = 0;
		let availKb = 0;
		for (const line of raw.split("\n")) {
			if (line.startsWith("MemTotal:")) {
				totalKb = Number.parseInt(line.replace(/\D+/g, ""), 10) || 0;
			} else if (line.startsWith("MemAvailable:")) {
				availKb = Number.parseInt(line.replace(/\D+/g, ""), 10) || 0;
			}
			if (totalKb > 0 && availKb > 0) break;
		}
		if (totalKb > 0 && availKb > 0) {
			return {
				availableMib: Math.round(availKb / 1024),
				totalMib: Math.round(totalKb / 1024),
			};
		}
	} catch {
		// Fall back to os module on non-Linux hosts.
	}
	return {
		availableMib: Math.round(os.freemem() / (1024 * 1024)),
		totalMib: Math.round(os.totalmem() / (1024 * 1024)),
	};
}

export function resolveLocalServerOrigin(rawUrl?: string): string {
	const candidate = (rawUrl || process.env.STRATA_BASE_URL || process.env.LLAMA_SERVER_URL || "http://127.0.0.1:8080")
		.split(";")[0]
		.trim()
		.replace(/\/+$/, "");
	return candidate.endsWith("/v1") ? candidate.slice(0, -3) : candidate;
}

/**
 * Returns true if `rawUrl` targets loopback, RFC1918 LAN, link-local, Tailscale CGNAT (`100.64.0.0/10`),
 * Tailscale IPv6/ULA (`fc00::/7`), `.ts.net` MagicDNS, or single-label/mDNS local hostnames.
 */
export function isPrivateOrLoopbackUrl(rawUrl?: string): boolean {
	if (!rawUrl || !rawUrl.trim()) return false;
	const first = rawUrl.split(";")[0].trim();
	let parsed: URL;
	try {
		parsed = new URL(first);
	} catch {
		return false;
	}
	if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return false;

	const host = parsed.hostname.toLowerCase().replace(/^\[|\]$/g, "");
	if (!host) return false;

	if (
		host === "localhost" ||
		host.endsWith(".localhost") ||
		host === "0.0.0.0" ||
		host === "::1" ||
		host === "::" ||
		host.endsWith(".ts.net") ||
		host.endsWith(".local") ||
		host.endsWith(".lan") ||
		host.endsWith(".internal") ||
		host.endsWith(".home.arpa")
	) {
		return true;
	}

	// IPv6 ULA (including Tailscale fd7a:115c:a1e0::/48) or link-local
	if (host.includes(":")) {
		return /^(?:fc|fd|fe80:)/i.test(host);
	}

	const ipv4Match = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(host);
	if (ipv4Match) {
		const octets = [
			Number.parseInt(ipv4Match[1], 10),
			Number.parseInt(ipv4Match[2], 10),
			Number.parseInt(ipv4Match[3], 10),
			Number.parseInt(ipv4Match[4], 10),
		];
		if (octets.some((o) => o < 0 || o > 255)) return false;
		const [o1, o2] = octets;
		if (o1 === 127 || o1 === 10) return true;
		if (o1 === 192 && o2 === 168) return true;
		if (o1 === 172 && o2 >= 16 && o2 <= 31) return true;
		if (o1 === 169 && o2 === 254) return true;
		// Tailscale CGNAT range: 100.64.0.0/10 (100.64.0.0 - 100.127.255.255)
		if (o1 === 100 && o2 >= 64 && o2 <= 127) return true;
		return false;
	}

	// Single-label LAN / Tailscale MagicDNS hostnames (e.g. http://workstation:8080)
	if (!host.includes(".")) return true;

	return false;
}

async function fetchJsonWithTimeout(url: string, timeoutMs: number, headers?: Record<string, string>): Promise<any | null> {
	const controller = new AbortController();
	const timer = setTimeout(() => controller.abort(), timeoutMs);
	try {
		const res = await fetch(url, {
			method: "GET",
			headers: { Accept: "application/json", ...(headers ?? {}) },
			signal: controller.signal,
		});
		if (!res.ok) return null;
		return await res.json();
	} catch {
		return null;
	} finally {
		clearTimeout(timer);
	}
}

export async function pollStrataTelemetry(options?: {
	baseUrl?: string;
	timeoutMs?: number;
	headers?: Record<string, string>;
}): Promise<StrataTelemetry> {
	const origin = resolveLocalServerOrigin(options?.baseUrl);
	const timeoutMs = options?.timeoutMs ?? 1200;
	const mem = readLinuxMemInfo();

	const [status, metrics] = await Promise.all([
		fetchJsonWithTimeout(`${origin}/v1/status`, timeoutMs, options?.headers),
		fetchJsonWithTimeout(`${origin}/metrics`, timeoutMs, options?.headers),
	]);

	if (!status && !metrics) {
		return {
			reachable: false,
			isStrata: false,
			baseUrl: origin,
			servingSlots: 1,
			inFlight: 0,
			queued: 0,
			phase: null,
			convCacheMib: 0,
			convCacheSlots: 0,
			convCacheMinFreeMib: 2560,
			convParkedCount: 0,
			convRefusedRamFloor: 0,
			hostFreeRamMib: mem.availableMib,
			hostTotalRamMib: mem.totalMib,
		};
	}

	const eng = metrics?.engine ?? {};
	const conv = metrics?.conversation_cache ?? {};
	const lastReq = Array.isArray(metrics?.requests) && metrics.requests.length > 0 ? metrics.requests[0] : undefined;
	const servingSlots = Math.max(
		1,
		Number(status?.concurrency?.serving ?? eng?.batch_slots ?? 1) || 1,
	);

	return {
		reachable: true,
		isStrata: status?.service === "strata" || typeof eng?.conversation_cache_mib === "number",
		baseUrl: origin,
		model: status?.model ?? eng?.model,
		loaded: Boolean(status?.loaded ?? true),
		maxContext: Number(status?.context?.native ?? eng?.max_context ?? 0) || undefined,
		servingSlots,
		inFlight: Number(status?.activity?.in_flight ?? 0) || 0,
		queued: Number(metrics?.live?.queued ?? 0) || 0,
		phase: metrics?.live?.phase ?? null,
		expertSlots: typeof eng?.expert_slots === "number" ? eng.expert_slots : undefined,
		expertCacheMib: typeof eng?.expert_cache_mib === "number" ? eng.expert_cache_mib : undefined,
		arenaMib: typeof eng?.arena_mib === "number" ? eng.arena_mib : undefined,
		convCacheMib: Number(eng?.conversation_cache_mib ?? conv?.budget_mib ?? 0) || 0,
		convCacheSlots: Number(eng?.conversation_cache_slots ?? conv?.slots ?? 0) || 0,
		convCacheMinFreeMib: Number(eng?.conversation_cache_min_free_mib ?? 2560) || 2560,
		convParkedCount: Number(conv?.parked ?? 0) || 0,
		convRefusedRamFloor: Number(conv?.refused?.ram_floor ?? 0) || 0,
		lastPromptTokens:
			typeof lastReq?.prompt_tokens === "number"
				? lastReq.prompt_tokens
				: typeof status?.last_timings?.cache_n === "number"
					? status.last_timings.cache_n + (status.last_timings.prompt_n ?? 0)
					: undefined,
		lastReusedTokens:
			typeof lastReq?.reused === "number"
				? lastReq.reused
				: typeof status?.last_timings?.cache_n === "number"
					? status.last_timings.cache_n
					: undefined,
		lastDecodeTokS:
			typeof lastReq?.decode_tok_s === "number"
				? lastReq.decode_tok_s
				: typeof status?.last_timings?.predicted_per_second === "number"
					? status.last_timings.predicted_per_second
					: undefined,
		vramUsedMib: typeof status?.machine?.gpu?.used_mib === "number" ? status.machine.gpu.used_mib : undefined,
		vramTotalMib: typeof status?.machine?.gpu?.total_mib === "number" ? status.machine.gpu.total_mib : undefined,
		hostFreeRamMib: mem.availableMib,
		hostTotalRamMib: mem.totalMib,
	};
}

/**
 * Closed-loop concurrency scheduler:
 * 1. Never exceeds the local engine's active batch slot count (`servingSlots`).
 * 2. Protects Strata's `conversation_cache_min_free_mib` RAM floor + parent conversation
 *    parking snapshot + per-child Node/tool RSS so parallel subagents neither evict a
 *    long parent context nor trigger Linux OOM.
 */
export function computeSubagentBudget(params: {
	requestedConcurrency: number;
	taskCount: number;
	parentContextTokens: number;
	telemetry: StrataTelemetry;
}): SubagentBudgetDecision {
	const requested = Math.max(1, Math.min(params.requestedConcurrency, params.taskCount));
	const servingSlots = Math.max(1, params.telemetry.servingSlots);
	const slotCapped = params.telemetry.reachable ? Math.min(requested, servingSlots) : requested;

	// Estimate parent KV + recurrent snapshot footprint (~15 KiB/token for int8 hybrid state)
	const parentParkMib = Math.ceil((Math.max(0, params.parentContextTokens) * 15) / 1024);
	const parkingFloorMib = params.telemetry.isStrata ? params.telemetry.convCacheMinFreeMib : 2048;
	const safetyMarginMib = 1024;
	const perSubagentProcessMib = 450;

	const baseRequiredMib = parkingFloorMib + parentParkMib + safetyMarginMib;
	const availableForChildrenMib = params.telemetry.hostFreeRamMib - baseRequiredMib;
	const ramSafeSlots =
		availableForChildrenMib <= perSubagentProcessMib
			? 1
			: Math.max(1, Math.floor(availableForChildrenMib / perSubagentProcessMib));

	const effective = Math.max(1, Math.min(slotCapped, ramSafeSlots));
	const requiredSafeRamMib = baseRequiredMib + requested * perSubagentProcessMib;

	if (effective < requested) {
		const reasons: string[] = [];
		if (params.telemetry.reachable && servingSlots < requested) {
			reasons.push(`engine serving slots=${servingSlots}`);
		}
		if (ramSafeSlots < requested) {
			reasons.push(
				`free RAM=${params.telemetry.hostFreeRamMib} MiB (need >=${requiredSafeRamMib} MiB above ${parkingFloorMib} MiB parking floor + ${parentParkMib} MiB parent snapshot)`,
			);
		}
		return {
			effectiveConcurrency: effective,
			requestedConcurrency: requested,
			servingSlots,
			hostFreeRamMib: params.telemetry.hostFreeRamMib,
			requiredSafeRamMib,
			throttled: true,
			reason: `Clamped parallel subagents ${requested} -> ${effective} (${reasons.join("; ")})`,
		};
	}

	return {
		effectiveConcurrency: effective,
		requestedConcurrency: requested,
		servingSlots,
		hostFreeRamMib: params.telemetry.hostFreeRamMib,
		requiredSafeRamMib,
		throttled: false,
	};
}

export function stripReasoningScratchpads(raw: string): string {
	return raw
		.replace(/<think>[\s\S]*?<\/think>/gi, "")
		.replace(/<scratchpad>[\s\S]*?<\/scratchpad>/gi, "")
		.replace(/<analysis>[\s\S]*?<\/analysis>/gi, "")
		.trim();
}

export interface OneShotCompletionResult {
	text: string;
	usage?: Usage;
	usedStrataOneShot: boolean;
}

/**
 * Provider-agnostic one-shot completion for compaction & handoff.
 *
 * Pi's native compaction calls do NOT pass through `before_provider_request`.
 * Calling Strata's `/v1/chat/completions` directly with `strata_checkpoint: false` (`ckpt=0`)
 * and `reasoning_effort: "low"` guarantees that dead one-shot summarization prompts never
 * allocate checkpoints or evict parked conversations in Strata's RAM cache.
 */
export async function completeOneShotSummary(params: {
	baseUrl?: string;
	apiKey?: string;
	headers?: Record<string, string>;
	modelId: string;
	systemPrompt?: string;
	userPrompt: string;
	maxTokens?: number;
	signal?: AbortSignal;
}): Promise<OneShotCompletionResult | null> {
	const origin = resolveLocalServerOrigin(params.baseUrl);
	const messages: Array<{ role: string; content: string }> = [];
	if (params.systemPrompt) {
		messages.push({ role: "system", content: params.systemPrompt });
	}
	messages.push({ role: "user", content: params.userPrompt });

	const reqHeaders: Record<string, string> = {
		"Content-Type": "application/json",
		...(params.headers ?? {}),
	};
	if (params.apiKey) {
		reqHeaders.Authorization = `Bearer ${params.apiKey}`;
	}

	const payload = {
		model: params.modelId,
		messages,
		stream: false,
		temperature: 0.2,
		max_completion_tokens: params.maxTokens ?? 6144,
		reasoning_effort: "low",
		reasoning_budget_tokens: 1024,
		strata_checkpoint: false,
	};

	const res = await fetch(`${origin}/v1/chat/completions`, {
		method: "POST",
		headers: reqHeaders,
		body: JSON.stringify(payload),
		signal: params.signal,
	});
	if (!res.ok) {
		return null;
	}
	const data = (await res.json()) as any;
	const choice = data?.choices?.[0]?.message;
	const rawContent = typeof choice?.content === "string" ? choice.content : "";
	const cleaned = stripReasoningScratchpads(rawContent);
	if (!cleaned) return null;

	const promptTokens = Number(data?.usage?.prompt_tokens ?? 0) || 0;
	const completionTokens = Number(data?.usage?.completion_tokens ?? 0) || 0;
	const cachedTokens = Number(data?.usage?.prompt_tokens_details?.cached_tokens ?? 0) || 0;

	return {
		text: cleaned,
		usage: {
			input: Math.max(0, promptTokens - cachedTokens),
			output: completionTokens,
			cacheRead: cachedTokens,
			cacheWrite: 0,
			totalTokens: promptTokens + completionTokens,
			cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
		},
		usedStrataOneShot: true,
	};
}
