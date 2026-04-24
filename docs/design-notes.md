# Design notes

A few decisions deserve explanation.

## The connector is where the interesting choices live

The projector (a.k.a. the *connector* or *adapter*) is the only part that has to
bridge two representation spaces. loqui ships three:

- **`LinearProjector`** — optional frame stacking, then one affine map. The
  strongest simple baseline. It has a closed-form `fit` (least squares), so you
  can align it to target embeddings without any gradient machinery.
- **`MLPProjector`** — a GELU bottleneck for a little nonlinearity.
- **`WindowQFormerProjector`** — learnable query tokens cross-attend to a sliding
  window of speech frames, summarising each window into a fixed number of tokens.
  This is the window-level Q-Former idea: a 30 s clip at 100 frames/s (3000
  frames) becomes a handful of tokens, which is what makes feeding audio to an
  LLM tractable.

### Window-level Q-Former, concretely

For `window_frames = w`, `stride_frames = s` and `num_query = q`, an input of `T`
frames is cut into `⌈T / s⌉` windows; each window is reduced — independently —
to `q` tokens by cross attention. So the output length is `⌈T / s⌉ · q`,
independent of `w`. Non-overlapping windows (`s == w`) are the default.

## Why a NumPy core with a mock LLM

Every component in the core path runs on NumPy alone:

- CI is fast and green everywhere — no multi-gigabyte downloads in the default
  test matrix.
- The pipeline is reproducible bit-for-bit from a single integer seed.
- Contributors can read a forward pass instead of tracing through a deep-learning
  framework.

`EchoLM` is the linchpin of this: a deterministic, dependency-free stand-in that
implements the `LanguageModel` interface so the *entire* pipeline — encode,
project, splice, generate — is exercised end to end in tests. It is explicitly
**not** a real model; swap in `HFCausalLM` for substantive answers.

## Training the adapter

The usual recipe freezes the encoder and the LLM and trains only the adapter so
that projected speech tokens land near useful points in the LLM embedding space.

- **Linear adapter, closed form.** `LinearProjector.fit(features, targets)` solves
  a (ridge) least-squares problem aligning projected frames to target embeddings.
  No optimiser, no epochs.
- **Gradient training (optional `torch` extra).** `loqui.train` provides
  `torch.nn.Module` versions of the projectors plus `ProjectorTrainer`, which
  minimises MSE against target embeddings. A trained `TorchLinearProjector` can be
  exported back to a NumPy `LinearProjector` via `.to_numpy()` for dependency-light
  inference.

## Honest scope

loqui is a *framework*, not a pretrained checkpoint. It gives you the encoder
interface, the connector zoo, the embedding-splicing machinery, the prompt
plumbing, and the evaluation metrics. Bring your own encoder and LLM (the `hf`
extra makes that one import each) and train the adapter on your data.
