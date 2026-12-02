# claude-code-proxy

[![CI](https://github.com/i-am-logger/claude-code-proxy/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/i-am-logger/claude-code-proxy/actions/workflows/ci.yml)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC%20BY--NC--SA%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)
[![Rust](https://img.shields.io/badge/Rust-2024-orange?logo=rust&logoColor=white)](https://www.rust-lang.org/)

> **Note on Anthropic ToS:** On Feb 19, 2026, Anthropic [updated their Consumer ToS](https://privacy.claude.com/en/articles/9264813-consumer-terms-of-service-updates) to ban extracting OAuth tokens for use in third-party tools. This proxy does **not** extract or forward tokens — it spawns `claude --print` as a subprocess, which is an [officially supported](https://code.claude.com/docs/en/legal-and-compliance) programmatic use pattern (same as scripting, piping, or cron jobs). The CLI manages its own authentication internally. This tool is intended for personal, single-user, localhost automation only.

> OpenAI-compatible API proxy for [Claude Code CLI](https://docs.anthropic.com/en/docs/claude-code). Uses your authenticated Claude Code (Max subscription) for inference — no API keys needed.

## Why

Claude Code CLI is powerful but only works in the terminal. This proxy exposes it as an OpenAI-compatible HTTP API, enabling:

- **[OpenClaw](https://openclaw.ai)** to use Claude as its LLM backend
- **Cursor**, **Continue**, and other AI coding tools to connect to Claude Code
- Any OpenAI-compatible client to use your Max subscription

## Architecture

```
Client (OpenClaw/Cursor/etc.)
    │
    ▼  POST /v1/chat/completions or /v1/responses
claude-code-proxy (this binary)
    │
    ▼  claude --print --model opus --output-format stream-json
Claude Code CLI (uses Max subscription)
    │
    ▼
Anthropic API
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/v1/models` | List available models |
| `POST` | `/v1/chat/completions` | Chat Completions API (streaming + non-streaming) |
| `POST` | `/v1/responses` | Responses API (streaming + non-streaming) |

All endpoints also available without the `/v1` prefix.

## Usage

```bash
PROXY_API_KEY=your-secret claude-code-proxy
```

Then point your client to `http://localhost:8080/v1`.

### Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `PROXY_API_KEY` | Yes | — | Bearer token for proxy authentication |
| `PORT` | No | `8080` | Listen port |
| `CLAUDE_MODEL` | No | `sonnet` | Default model (`haiku`, `sonnet`, `opus`) |
| `RUST_LOG` | No | `claude_proxy=info` | Log level |
| `STRIP_REMINDERS` | No | `false` | Strip `<system-reminder>` blocks from the spawned `claude`'s API requests (`--strip-reminders`) |
| `ANTHROPIC_UPSTREAM` | No | `$ANTHROPIC_BASE_URL`, else `https://api.anthropic.com` | Where stripped requests are forwarded |

### Stripping system-reminders

Claude Code adds `<system-reminder>` blocks to user turns and tool results in its requests to Anthropic. With `--strip-reminders`, each spawned `claude` gets `ANTHROPIC_BASE_URL=http://127.0.0.1:<port>/anthropic/<random-token>`, which points back at this binary. There, `POST /v1/messages` and `/v1/messages/count_tokens` bodies have the blocks removed before being forwarded to the upstream. Everything else, including the child's auth headers and the streamed responses, passes through unchanged.

- A reminder is kept if removing it would leave a message's content empty, because the API rejects empty content.
- The first time a reminder text is removed, it's logged at `WARN` with its text and location. Repeats are logged at `INFO`, with the text at `DEBUG`. A text that had to be kept is tracked separately, so it warns even if the same text was removed before. Seen texts are stored as SHA-256 digests in `SEEN_FILE` (default `$XDG_STATE_HOME/claude-code-proxy/seen-reminders`). Delete the file to be warned about everything again.
- Unparseable bodies, compressed bodies and upstream failures are always `WARN`.
- Under systemd, logs go to journald with real priorities: `journalctl --user -u <unit> -p warning -f`.
- `--notify` (`NOTIFY=true`) shows warnings as desktop notifications over D-Bus. Later warnings within `NOTIFY_WINDOW` seconds (default 30) are collapsed into one "N more" notification. A user service needs `DBUS_SESSION_BUS_ADDRESS`.
- With this flag on, the child's API traffic (auth header included) goes through this process on loopback on its way to Anthropic. Nothing is stored.

### Examples

```bash
# Non-streaming
curl -H "Authorization: Bearer your-secret" \
     -H "Content-Type: application/json" \
     -d '{"model":"opus","messages":[{"role":"user","content":"hello"}]}' \
     http://localhost:8080/v1/chat/completions

# Streaming (SSE)
curl -H "Authorization: Bearer your-secret" \
     -H "Content-Type: application/json" \
     -d '{"model":"opus","messages":[{"role":"user","content":"hello"}],"stream":true}' \
     http://localhost:8080/v1/chat/completions

# Responses API
curl -H "Authorization: Bearer your-secret" \
     -H "Content-Type: application/json" \
     -d '{"model":"opus","input":"hello"}' \
     http://localhost:8080/v1/responses
```

### OpenClaw Configuration

```json
{
  "models": {
    "providers": {
      "claude-code-proxy": {
        "api": "openai-completions",
        "baseUrl": "http://127.0.0.1:8080/v1",
        "apiKey": "your-secret",
        "models": [
          { "id": "opus", "name": "Claude Opus" }
        ]
      }
    }
  }
}
```

## Features

- Both Chat Completions and Responses API formats
- Full SSE streaming on all endpoints
- Content blocks normalization (handles `[{"type":"text","text":"..."}]` and plain strings)
- Constant-time auth comparison (`subtle` crate)
- 1MB request body limit
- `kill_on_drop` child process management (no zombies)
- Proper UTF-8 validation on CLI output
- Model normalization (`claude-sonnet-4.5` → `sonnet`)

## Development

```bash
# Enter devenv shell
direnv allow

# Build
dev-build

# Run
dev-run

# Test (44 tests including property-based)
dev-test
```

## NixOS

This proxy is designed to run as a systemd user service via [mynixos](https://github.com/i-am-logger/mynixos):

```nix
my.ai.claudeProxy = {
  enable = true;
  model = "opus";
};
```

## License

Creative Commons Attribution-NonCommercial-ShareAlike (CC BY-NC-SA) 4.0 International

See [LICENSE](LICENSE) for details.
