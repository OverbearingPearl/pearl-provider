# pearl-provider

The shared model-provider boundary for the PEARL family.

This workspace contains:

- `pearl-provider` — the protocol-neutral `Provider` contract, request and reply
  types, the shared SSE frame decoder, credentials, and endpoint routing.
- `pearl-openai-chat-completions` — the OpenAI-compatible `/chat/completions`
  wire: request encoding, response parsing, streaming, and OpenAI-compatible
  thinking dialects.
- `pearl-openai-responses` — the OpenAI Responses API wire.
- `pearl-anthropic-messages` — the Anthropic Messages API wire, with its own
  `x-api-key` and `anthropic-version` headers.
- `pearl-gemini-generate-content` — the native Gemini wire:
  `generateContent` answers whole and `streamGenerateContent` streams, both
  under the one `Provider` contract.
- `pearl-protocols` — the selection facade executables use to build a provider
  for a chosen protocol without binding their business crates to one wire.

Every wire implements one method: `stream`, which hands each piece of the
answer to a callback (`Delta::Text`, `Reasoning`, `ToolCall`) and returns the
whole `Completion`. A wire whose endpoint refuses streaming falls back once to
one whole request and reports no delta; the caller sees the same completion
shape, with timing unmeasured. A caller that only wants the final result passes
an empty callback. The Server-Sent Events frame is shared through
`pearl-provider::sse`.

Further protocol crates belong in this workspace so their versions and the
contract they implement move together. Each wire classifies its own refusal
wording into `pearl-provider`'s neutral `RefusalKind`, and `pearl-protocols`
selects the wire for executables.

Part of the [PEARL](https://github.com/OverbearingPearl/pearl-agent) family.
