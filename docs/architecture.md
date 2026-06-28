# Architecture

loqui is a small framework with one job: connect a **speech encoder** to a
**language model** so the language model can answer questions about audio. It
does this the way modern SpeechLLMs do — by splicing projected speech
representations directly into the LLM's input-embedding sequence.

## The data flow

```
                ┌───────────┐   ┌────────────┐   ┌───────────────┐
 waveform ─────▶│  Encoder  │──▶│ Projector  │──▶│   fuse with   │
 (np.ndarray)   │ (log-mel/ │   │ (linear /  │   │  text prompt  │
                │  whisper) │   │  mlp /     │   │  at <speech>  │
                └───────────┘   │  q-former) │   └──────┬────────┘
                                └────────────┘          │
                                                        ▼
                                               ┌──────────────────┐
                                               │  Language model  │──▶ answer
                                               │ (EchoLM / HF LM) │
                                               └──────────────────┘
```

1. **Encoder** (`loqui.encoders`) turns a waveform into a sequence of frame-level
   features `(num_frames, feature_dim)`. The built-in `LogMelEncoder` is pure
   NumPy; `WhisperEncoder` wraps a pretrained model (optional `hf` extra).
2. **Projector** (`loqui.projectors`) — the *connector* — maps those frames into
   a short sequence of *speech tokens* `(num_speech_tokens, embed_dim)` that live
   in the LLM's embedding space. Choices range from a linear adapter to a
   window-level Q-Former.
3. **Prompt + fusion** (`loqui.prompt`, `loqui.embedding_merge`) renders a text
   prompt containing a `<speech>` placeholder, then replaces that placeholder —
   at the embedding level — with the projected speech tokens.
4. **Language model** (`loqui.llm`) generates an answer from the fused embedding
   sequence. The built-in `EchoLM` is a deterministic mock so the pipeline runs
   with no heavy dependencies; `HFCausalLM` plugs in a real causal LM.

## Why embedding-level splicing?

A frozen text LLM has no token id for "audio". Instead of inventing one, loqui
builds the input sequence directly in embedding space: `text_before · speech ·
text_after`. The model consumes a normal embedding sequence and never needs to
know some of it came from audio. This is the mechanism behind systems like
SALMONN and BLSP, and it is implemented in `loqui.embedding_merge.merge_embeddings`.

## Components are pluggable

Every stage is an abstract base class — `SpeechEncoder`, `ModalityProjector`,
`LanguageModel` — and concrete implementations register themselves by name in
`loqui.registry`. That makes a whole pipeline describable by a small config:

```json
{
  "encoder": "logmel",
  "projector": {"name": "qformer", "options": {"num_query": 4}},
  "llm": {"name": "echo", "options": {"embed_dim": 64}}
}
```

`build_pipeline` auto-wires the dimensions: the projector's input dim defaults to
the encoder's output dim, and its output dim to the LLM's embedding dim.

## Dependency-light core

The core (encoder + projectors + EchoLM + pipeline + metrics + CLI) depends only
on NumPy. Heavy backends live behind extras (`hf`, `torch`) and are imported
lazily, so a plain `pip install loqui` stays small and the test-suite runs
anywhere. See [design-notes.md](design-notes.md) for the reasoning.
