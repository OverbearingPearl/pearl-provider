# pearl-provider

The shared model-provider boundary for the PEARL family.

This workspace contains:

- `pearl-provider` — the protocol-neutral `Provider` contract, request and reply
  types, credentials, and endpoint routing.
- `pearl-openai-chat-completions` — the OpenAI-compatible `/chat/completions`
  wire: request encoding, response parsing, streaming-ready wire details, and
  OpenAI-compatible thinking dialects.
- `pearl-protocols` — the selection facade executables use to build a provider
  for a chosen protocol without binding their business crates to one wire.

Further protocol crates, such as `pearl-openai-responses` and
`pearl-anthropic-messages`, belong in this workspace so their versions and the
contract they implement move together.

Part of the [PEARL](https://github.com/OverbearingPearl/pearl-agent) family.
