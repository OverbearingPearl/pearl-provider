# pearl-provider

The shared model-provider boundary for the PEARL family.

This workspace contains:

- `pearl-provider` — the protocol-neutral `Provider` contract, request and reply
  types, credentials, and endpoint routing.
- `pearl-openai-chat-completions` — the OpenAI-compatible `/chat/completions`
  wire: request encoding, response parsing, streaming-ready wire details, and
  OpenAI-compatible thinking dialects.
- `pearl-openai-responses` — the OpenAI Responses API wire.
- `pearl-anthropic-messages` — the Anthropic Messages API wire, with its own
  `x-api-key` and `anthropic-version` headers.
- `pearl-gemini-generate-content` — the native Gemini `generateContent` wire.
  It deliberately uses the non-streaming endpoint while the provider contract
  returns one completion; `streamGenerateContent` waits for a streaming
  contract.
- `pearl-protocols` — the selection facade executables use to build a provider
  for a chosen protocol without binding their business crates to one wire.

Further protocol crates belong in this workspace so their versions and the
contract they implement move together. Each wire classifies its own refusal
wording into `pearl-provider`'s neutral `RefusalKind`, and `pearl-protocols`
selects the wire for executables.

Part of the [PEARL](https://github.com/OverbearingPearl/pearl-agent) family.
