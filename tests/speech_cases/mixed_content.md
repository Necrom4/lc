# Release Notes v2.5.1

This release fixes critical bugs and improves stability.

## Changes

- Fixed header parsing in `lc.rendering.speech`
- Updated dependencies to version 1.2.3
- Added support for new TTS backends

## Example Usage

```python
from lc.planes import TTYRenderer

r = TTYRenderer(session)
r.event_stream_chunk("Hello world!")
```

## Benchmarks

| Backend | Latency | Quality |
|---------|---------|---------|
| OpenAI  | 120ms   | High    |
| Local   | 45ms    | Medium  |

For more info, visit [our docs](https://example.com/docs) or email dev@example.com.
