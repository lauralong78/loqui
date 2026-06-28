# 02 · A custom connector

A `ModalityProjector` is anything with `input_dim`, `output_dim`, and a
`project(features) -> speech_tokens` method. This example implements an
attention-pooling connector that reduces the entire speech sequence to a single
token, then drops it into a pipeline like any built-in projector.

```bash
python run.py
```

To make a custom component available by name in configs, register it:

```python
from loqui.registry import PROJECTORS
PROJECTORS.register("attn_pool", AttentionPoolProjector)
```
