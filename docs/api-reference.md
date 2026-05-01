# API reference

A quick map of the public surface. Everything below is importable from the
top-level `loqui` package.

## Pipeline

### `SpeechQAPipeline(encoder, projector, llm, *, template=None)`
Ties the components together. Validates that `projector.input_dim ==
encoder.output_dim` and `projector.output_dim == llm.embed_dim`.

- `answer(waveform, question, *, sample_rate=16000, max_new_tokens=64) -> str`
- `generate(waveform, question, ...) -> GenerationOutput`
- `answer_file(path, question, *, max_new_tokens=64) -> str` — loads a WAV
  (mono, resampled to the encoder rate) and answers.
- `classmethod from_config(config)` — `config` may be a `PipelineConfig`, a dict,
  or a path to a JSON/YAML file.

## Configuration

- `PipelineConfig` / `ComponentSpec` — declarative pipeline description.
- `build_pipeline(config) -> SpeechQAPipeline` — auto-wires projector dims from
  the encoder and LLM.
- `pipeline_from_dict(spec)` / `load_config(path)`.

## Encoders (`loqui.encoders`)

- `SpeechEncoder` — ABC: `encode(waveform, sample_rate) -> EncoderOutput`,
  `output_dim`.
- `EncoderOutput(features, frame_rate)` — `num_frames`, `feature_dim`, `duration`.
- `LogMelEncoder(sample_rate=16000, n_fft=400, hop_length=160, n_mels=80, ...)`.
- `WhisperEncoder(model_name, device, sample_rate)` — optional `hf` extra.

## Projectors (`loqui.projectors`)

- `ModalityProjector` — ABC: `project(features) -> speech_tokens`, `input_dim`,
  `output_dim`.
- `LinearProjector(input_dim, output_dim, *, stack=1, ...)` — plus
  `fit(features, targets, *, ridge=0.0)`.
- `MLPProjector(input_dim, output_dim, hidden_dim=None, *, stack=1, ...)`.
- `WindowQFormerProjector(input_dim, output_dim, *, num_query=1, d_model=256,
  num_heads=4, window_frames=50, stride_frames=None, ...)`.

## Language models (`loqui.llm`)

- `LanguageModel` — ABC: `embed_dim`, `embed_text(text)`, `generate(inputs_embeds,
  ...) -> GenerationOutput`.
- `GenerationOutput(text, token_ids)`.
- `EchoLM(embed_dim=64, vocab=None, *, reflect=True, seed=0)` — mock backend.
- `HFCausalLM(model_name, device)` — optional `hf` extra.

## Prompting (`loqui.prompt`)

- `PromptTemplate(template, placeholder)` — `render(question)`, `segments(question)`.
- `Conversation(system=None)` — `.user()`, `.assistant()`, `.render()`.
- `merge_embeddings(segments, speech_tokens, embed_text, *, embed_dim)` (in
  `loqui.embedding_merge`) → `FusedPrompt`.

## Data & metrics

- `SQADataset` / `SQAExample` — JSONL manifests (`from_jsonl`, `to_jsonl`).
- `normalize_text`, `exact_match`, `token_f1`, `word_error_rate`, `evaluate`.

## Training (`loqui.train`, optional `torch` extra)

- `TorchLinearProjector`, `TorchMLPProjector`, `ProjectorTrainer`.
