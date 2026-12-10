/**
 * pi-nvidia-inference — NVIDIA Inference API provider for Pi.
 *
 * Registers the `nvidia-inference` provider against NVIDIA's OpenAI-compatible
 * inference endpoint (https://inference-api.nvidia.com/v1) and refreshes the
 * model catalog from the live `/v1/models` endpoint on every Pi startup.
 *
 * Model routing:
 * - Chat-mode models use the `openai-completions` API.
 * - Responses-mode models use the `openai-responses` API.
 * - Non-chat endpoint modes (embedding, rerank, tts, image generation,
 *   realtime, batch, completion, evaluation, video) are skipped: Pi has no
 *   registered implementation for them.
 * - Context/output limits come from the endpoint's `max_input_tokens` /
 *   `max_output_tokens` fields, with conservative defaults when absent.
 *
 * Pricing: NVIDIA's endpoint publishes no prices, so costs are merged from a
 * models.dev snapshot matched by model ID (vendor-canonical provider first,
 * aggregator estimates last). The snapshot is re-fetched from
 * https://models.dev/api.json when older than 7 days, or via /nvidia-refresh.
 * Prices are best-effort list prices; models without published pricing stay
 * at zero.
 *
 * Authentication (no secrets in this package):
 * 1. `$NVIDIA_API_KEY` environment variable, or
 * 2. a key file at `$NVIDIA_API_KEY_FILE`, or
 * 3. a credential stored with `/login` (provider `nvidia-inference`).
 * The catalog refresh uses the same sources; without any of them it falls
 * back to the cached snapshot in ~/.pi/agent/nvidia-inference-models.json.
 */
import type { ExtensionAPI, ProviderConfig } from "@earendil-works/pi-coding-agent";
import { readFileSync, writeFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import path from "node:path";

const PROVIDER_ID = "nvidia-inference";
const BASE_URL = "https://inference-api.nvidia.com/v1";
const AGENT_DIR = path.join(homedir(), ".pi", "agent");
const CACHE_FILE = path.join(AGENT_DIR, "nvidia-inference-models.json");
const PRICING_FILE = path.join(AGENT_DIR, "nvidia-inference-pricing.json");
const FETCH_TIMEOUT_MS = 15_000;
const PRICING_TIMEOUT_MS = 30_000;
const PRICING_MAX_AGE_MS = 7 * 24 * 60 * 60 * 1000;

const DEFAULT_CONTEXT_WINDOW = 131_072;
const DEFAULT_MAX_TOKENS = 16_384;

/** Endpoint modes Pi can stream through a supported API implementation. */
const API_BY_MODE: Record<string, string> = {
  chat: "openai-completions",
  responses: "openai-responses",
};

const REASONING_RE = /(reasoner|reasoning|thinking|codex|deepseek-r\d|nemotron-ultra|-\d[.]\d*-(?:flash|pro)$)/i;
const VISION_RE = /(vision|-vl($|-)|omni|paddleocr|gemini|claude|gpt-4o)/i;

/** Most authoritative pricing sources first: vendor-canonical, then NVIDIA, then aggregators. */
const PREFERRED_PROVIDERS = [
  "anthropic", "openai", "google", "xai", "zhipuai", "z-ai", "moonshotai", "deepseek", "deepseek-ai",
  "minimax", "minimaxai", "alibaba", "qwen", "mistral", "mistralai", "meta-llama", "meta", "microsoft",
  "perplexity", "paddlepaddle", "baidu", "cohere", "amazon", "thinkingmachines", "aikidosec", "nvidia",
  "openrouter", "azure", "vertex", "github-copilot", "opencode", "poe", "nano-gpt", "siliconflow", "vultr",
];

interface NvidiaCatalogEntry {
  id: string;
  mode?: string;
  max_input_tokens?: number;
  max_output_tokens?: number;
}

interface Cost {
  input: number;
  output: number;
  cacheRead: number;
  cacheWrite: number;
}

interface PricingFile {
  updatedAt?: string;
  models?: Record<string, Cost>;
}

interface CachedCatalog {
  fetchedAt: string;
  entries: NvidiaCatalogEntry[];
}

/** Key sources available outside a request context (env-based, never embedded). */
function resolveEnvApiKey(): string | undefined {
  const fromEnv = process.env.NVIDIA_API_KEY?.trim();
  if (fromEnv) return fromEnv;
  const keyFile = process.env.NVIDIA_API_KEY_FILE?.trim();
  if (keyFile) {
    try {
      return readFileSync(keyFile, "utf8").trim() || undefined;
    } catch {
      return undefined;
    }
  }
  return undefined;
}

function readCache(): NvidiaCatalogEntry[] {
  try {
    const parsed = JSON.parse(readFileSync(CACHE_FILE, "utf8")) as CachedCatalog;
    return Array.isArray(parsed.entries) ? parsed.entries : [];
  } catch {
    return [];
  }
}

function writeCache(entries: NvidiaCatalogEntry[]): void {
  try {
    const payload: CachedCatalog = { fetchedAt: new Date().toISOString(), entries };
    writeFileSync(CACHE_FILE, JSON.stringify(payload, null, 2) + "\n");
  } catch {
    // Cache writing is best-effort; never fail the refresh over it.
  }
}

function loadPricing(): Record<string, Cost> {
  try {
    const parsed = JSON.parse(readFileSync(PRICING_FILE, "utf8")) as PricingFile;
    return parsed.models ?? {};
  } catch {
    return {};
  }
}

function pricingIsStale(): boolean {
  try {
    const stats = statSync(PRICING_FILE);
    if (Date.now() - stats.mtimeMs > PRICING_MAX_AGE_MS) return true;
    const parsed = JSON.parse(readFileSync(PRICING_FILE, "utf8")) as PricingFile;
    return !parsed.models || Object.keys(parsed.models).length === 0;
  } catch {
    return true;
  }
}

function writePricing(models: Record<string, Cost>): void {
  try {
    const payload: PricingFile = { updatedAt: new Date().toISOString(), models };
    writeFileSync(PRICING_FILE, JSON.stringify(payload, null, 2) + "\n");
  } catch {
    // Best-effort; pricing stays zero on failure.
  }
}

function toModelDefinition(entry: NvidiaCatalogEntry, pricing: Record<string, Cost>) {
  const id = entry.id;
  const name = id.split("/").pop() ?? id;
  const cost = pricing[id];
  return {
    id,
    name,
    api: API_BY_MODE[entry.mode ?? "chat"],
    reasoning: REASONING_RE.test(id),
    input: VISION_RE.test(id) ? (["text", "image"] as const) : (["text"] as const),
    cost: cost ?? { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
    contextWindow: entry.max_input_tokens ?? DEFAULT_CONTEXT_WINDOW,
    maxTokens: entry.max_output_tokens ?? DEFAULT_MAX_TOKENS,
  };
}

function catalogToModels(entries: NvidiaCatalogEntry[], pricing: Record<string, Cost>) {
  return entries
    .filter((entry) => {
      if (!entry?.id || entry.id.startsWith("test/")) return false;
      return entry.mode !== undefined && entry.mode in API_BY_MODE;
    })
    .map((entry) => toModelDefinition(entry, pricing));
}

async function fetchCatalog(apiKey: string | undefined, signal: AbortSignal): Promise<NvidiaCatalogEntry[]> {
  if (!apiKey) throw new Error("No NVIDIA API key: set NVIDIA_API_KEY, NVIDIA_API_KEY_FILE, or run /login");
  const response = await fetch(`${BASE_URL}/models`, {
    headers: { Authorization: `Bearer ${apiKey}` },
    signal,
  });
  if (!response.ok) throw new Error(`NVIDIA /v1/models returned HTTP ${response.status}`);
  const payload = (await response.json()) as { data?: NvidiaCatalogEntry[] };
  const entries = payload.data ?? [];
  if (entries.length === 0) throw new Error("NVIDIA /v1/models returned an empty catalog");
  return entries;
}

/**
 * Fetch the live catalog with a bounded timeout; fall back to the cached
 * snapshot so Pi starts normally offline or before credentials exist.
 */
async function fetchCatalogWithFallback(
  apiKey: string | undefined,
  signal: AbortSignal,
): Promise<NvidiaCatalogEntry[]> {
  try {
    const entries = await fetchCatalog(apiKey, signal);
    writeCache(entries);
    return entries;
  } catch {
    return readCache();
  }
}

/**
 * Fetch models.dev and match prices for the given model IDs.
 * NVIDIA model IDs look like "<vendor>/<org>/<model>" (or "<org>/<model>").
 * Matching goes from vendor-canonical providers (anthropic, openai, google,
 * ...) through NVIDIA's own catalog entry down to bare-name aggregator
 * estimates; models without any published pricing are omitted.
 */
async function fetchPricingMap(
  modelIds: string[],
  signal: AbortSignal,
): Promise<Record<string, Cost>> {
  const response = await fetch("https://models.dev/api.json", { signal });
  if (!response.ok) throw new Error(`models.dev returned HTTP ${response.status}`);
  const catalog = (await response.json()) as Record<
    string,
    { models?: Record<string, { cost?: Record<string, number | undefined> }> }
  >;

  const byId = new Map<string, Array<{ provider: string; cost: Record<string, number | undefined> }>>();
  for (const [provider, pdata] of Object.entries(catalog)) {
    for (const [modelId, model] of Object.entries(pdata.models ?? {})) {
      const key = modelId.toLowerCase();
      const list = byId.get(key) ?? [];
      list.push({ provider, cost: model.cost ?? {} });
      byId.set(key, list);
    }
  }

  function pick(cands: Array<{ provider: string; cost: Record<string, number | undefined> }>) {
    const prefIndex = (provider: string) => {
      const i = PREFERRED_PROVIDERS.indexOf(provider);
      return i === -1 ? PREFERRED_PROVIDERS.length : i;
    };
    return cands.slice().sort((a, b) => {
      const az = a.cost.input || a.cost.output ? 0 : 1;
      const bz = b.cost.input || b.cost.output ? 0 : 1;
      return az - bz || prefIndex(a.provider) - prefIndex(b.provider) || a.provider.localeCompare(b.provider);
    })[0];
  }

  function toCost(cost: Record<string, number | undefined>): Cost {
    return {
      input: cost.input ?? 0,
      output: cost.output ?? 0,
      cacheRead: cost.cache_read ?? 0,
      cacheWrite: cost.cache_write ?? 0,
    };
  }

  const pricing: Record<string, Cost> = {};
  for (const nid of modelIds) {
    const parts = nid.split("/");
    const org = parts.length >= 3 ? parts[1] : "";
    const model = parts.length >= 3 ? parts.slice(2).join("/") : parts[parts.length - 1];
    const rules: Array<[string | null, string]> = [];
    if (org === "anthropic") {
      const base = model.replace(/^bedrock-/, "");
      rules.push(["anthropic", base], ["anthropic", `${base}-latest`]);
    }
    if (org === "openai") rules.push(["openai", model], ["openai", `${model}-latest`]);
    if (org === "google") rules.push(["google", model]);
    if (org === "zai-org") rules.push(["zhipuai", model], ["z-ai", `${org}/${model}`]);
    if (org === "mistralai" || org === "mistral") rules.push(["mistral", model]);
    if (org === "deepseek-ai") rules.push(["deepseek", model]);
    if (org === "minimaxai") rules.push(["minimax", model], ["minimaxai", `${org}/${model}`]);
    if (org === "qwen" || org === "alibaba") rules.push(["alibaba", model]);
    if (org === "xai") rules.push(["xai", model]);
    if (org === "perplexity") rules.push(["perplexity", model]);
    if (org === "baidu") rules.push(["paddlepaddle", model]);
    if (org === "meta") rules.push(["meta-llama", model], ["meta", model]);
    if (org === "microsoft") rules.push(["microsoft", model]);
    if (org === "amazon") rules.push(["amazon", model]);
    if (org === "aikidosec") rules.push(["aikidosec", model]);
    rules.push([org || null, model], ["nvidia", `${org}/${model}`], ["nvidia", model]);
    rules.push([null, org ? `${org}/${model}` : nid], [null, nid], [null, parts[parts.length - 1]]);

    let fallback: { provider: string; cost: Record<string, number | undefined> } | undefined;
    for (const [provider, key] of rules) {
      let cands = byId.get(key.toLowerCase());
      if (!cands) continue;
      if (provider) {
        const filtered = cands.filter((c) => c.provider === provider);
        if (filtered.length > 0) cands = filtered;
      }
      const chosen = pick(cands);
      if (chosen.cost.input || chosen.cost.output) {
        pricing[nid] = toCost(chosen.cost);
        break;
      }
      fallback = fallback ?? chosen;
    }
    if (!pricing[nid] && fallback) pricing[nid] = toCost(fallback.cost);
  }
  return pricing;
}

export default async function (pi: ExtensionAPI) {
  // Startup refresh: hit the live endpoint (bounded) so the catalog is current
  // every time Pi starts. Without env-based credentials, the cached snapshot
  // is used and /login users get the live catalog via /nvidia-refresh or the
  // next registry refresh.
  const entries = await fetchCatalogWithFallback(resolveEnvApiKey(), AbortSignal.timeout(FETCH_TIMEOUT_MS));

  // Merge pricing, re-fetching the models.dev snapshot only when it is stale.
  let pricing = loadPricing();
  if (pricingIsStale()) {
    try {
      pricing = await fetchPricingMap(
        entries.map((e) => e.id),
        AbortSignal.timeout(PRICING_TIMEOUT_MS),
      );
      writePricing(pricing);
    } catch {
      // Keep the previous pricing snapshot (or zeros) on failure.
    }
  }

  const buildConfig = (models: ReturnType<typeof catalogToModels>): ProviderConfig => {
    const config: ProviderConfig = {
      name: "NVIDIA Inference API",
      baseUrl: BASE_URL,
      api: "openai-completions",
      models,
      async refreshModels(context) {
        // Startup runs a refresh with allowNetwork=false ("restore cached
        // provider state"); only serve the snapshot then. Live fetches happen
        // when pi allows network (registry refresh, /nvidia-refresh).
        if (!context.allowNetwork) {
          return catalogToModels(readCache(), loadPricing());
        }
        // Prefer env-based credentials; fall back to the stored /login key.
        const apiKey = resolveEnvApiKey() ??
          (context.credential?.type === "api_key" ? context.credential.key : undefined);
        const refreshed = await fetchCatalogWithFallback(apiKey, context.signal);
        return catalogToModels(refreshed, loadPricing());
      },
    };
    // Point requests at the environment variable only when it is actually set;
    // otherwise Pi resolves the credential stored by /login.
    if (process.env.NVIDIA_API_KEY?.trim()) {
      config.apiKey = "$NVIDIA_API_KEY";
    } else if (process.env.NVIDIA_API_KEY_FILE?.trim()) {
      config.apiKey = `!cat "$NVIDIA_API_KEY_FILE"`;
    }
    return config;
  };

  pi.registerProvider(PROVIDER_ID, buildConfig(catalogToModels(entries, pricing)));

  pi.registerCommand("nvidia-refresh", {
    description: "Re-fetch the NVIDIA Inference API catalog and pricing",
    handler: async (_args, ctx) => {
      try {
        const apiKey = resolveEnvApiKey();
        const fresh = await fetchCatalogWithFallback(apiKey, AbortSignal.timeout(FETCH_TIMEOUT_MS));
        try {
          pricing = await fetchPricingMap(
            fresh.map((e) => e.id),
            AbortSignal.timeout(PRICING_TIMEOUT_MS),
          );
          writePricing(pricing);
        } catch {
          // Pricing refresh is optional; keep the existing snapshot.
        }
        await ctx.modelRegistry.refresh();
        ctx.ui.notify(`NVIDIA Inference API refreshed (${fresh.length} catalog entries)`, "info");
      } catch (error) {
        ctx.ui.notify(`Refresh failed: ${error instanceof Error ? error.message : String(error)}`, "error");
      }
    },
  });
}
