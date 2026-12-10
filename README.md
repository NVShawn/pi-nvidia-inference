# pi-nvidia-inference

[NVIDIA Inference API](https://build.nvidia.com) provider for the
[pi coding agent](https://pi.dev). Registers an `nvidia-inference` provider
whose model catalog is **refreshed live from the API on every pi start**, with
per-model pricing merged from [models.dev](https://models.dev).

No secrets are included in this package.

## Install

```bash
# private repo — requires GitHub access to nvshawn/pi-nvidia-inference
pi install git:github.com/nvshawn/pi-nvidia-inference@main

# or from a local checkout
pi install ./pi-nvidia-inference
```

> The repo is private: pi clones over HTTPS, so the installing machine needs
> git credentials for GitHub — with the GitHub CLI, run `gh auth setup-git`
> (or configure another credential helper) before `pi install`.

## Authenticate (pick one)

1. **Environment variable** — `export NVIDIA_API_KEY=nvapi-...`
2. **Key file** — `export NVIDIA_API_KEY_FILE=/path/to/key` (the extension
   reads the file; useful for secret-managed machines)
3. **`/login`** — run `/login` inside pi, choose *NVIDIA Inference API*, and
   paste the key; pi stores it in `~/.pi/agent/auth.json`

With option 3 alone, the catalog refresh skips the network until the first
`/nvidia-refresh` (or any model-registry refresh) because the extension has no
credential during startup; the provider itself works immediately.

## Updates

Git sources are pinned to the configured ref; `pi update --extensions`
re-fetches and reconciles the checkout to `main` on demand.

## What it does

- **Live catalog at startup** — fetches `GET /v1/models` each start (15s
  timeout) and registers every chat-capable model:
  - `chat`-mode → OpenAI Chat Completions
  - `responses`-mode → OpenAI Responses
  - embedding/rerank/TTS/image/realtime/video modes are skipped (pi has no
    implementation for them)
- **Limits** — `max_input_tokens` / `max_output_tokens` from the endpoint
- **Pricing** — models.dev snapshot matched by model ID, vendor-canonical
  providers first, refreshed automatically when older than 7 days
- **Offline fallback** — last good catalog and pricing snapshots are cached in
  `~/.pi/agent/nvidia-inference-models.json` and
  `~/.pi/agent/nvidia-inference-pricing.json` and used when the network is
  unavailable
- **`/nvidia-refresh`** — force a catalog + pricing refresh mid-session

## Caveats

- Prices are vendor/aggregator list prices, not NVIDIA's internal billing
  rates; NVIDIA-internal and preview models without published pricing report
  zero cost.
- Reasoning/vision capabilities are inferred from model names (heuristic).
