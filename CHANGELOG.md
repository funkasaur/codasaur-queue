# Changelog

## Unreleased

- Support HTTPS streaming and optional bearer authentication for llama-swap requests.
- Preserve JSON request token limits and sample configured sensors before starting the worker loop.
- Add history pruning, close CLI database readers, and document the metrics timer.
- Treat an hourly generation budget of zero as unlimited for all priorities.
- Record stop reasons and retain stopped-stream output for a configurable period, with failure review commands.
- Reject requests above the configured token ceiling and treat incomplete generation and invalid JSON-mode output as unsuccessful.
