"""Optional Whisper speech-encoder backend.

Requires the ``hf`` extra (``pip install loqui[hf]``). Imports of ``torch`` and
``transformers`` are deferred to construction so the core install stays light
and this module is import-safe even without those packages.
"""

from __future__ import annotations

import numpy as np

from loqui.audio.io import resample, to_mono
from loqui.encoders.base import EncoderOutput, SpeechEncoder
from loqui.types import Waveform

# Whisper's convolutional stack downsamples to ~50 frames per second.
_WHISPER_FRAME_RATE = 50.0


class WhisperEncoder(SpeechEncoder):
    """Wrap a pretrained Whisper encoder as a loqui :class:`SpeechEncoder`."""

    def __init__(
        self,
        model_name: str = "openai/whisper-base",
        device: str = "cpu",
        sample_rate: int = 16_000,
    ) -> None:
        try:
            import torch
            from transformers import WhisperFeatureExtractor, WhisperModel
        except ImportError as exc:  # pragma: no cover - exercised only without hf
            raise ImportError(
                "WhisperEncoder needs the 'hf' extra: pip install loqui[hf]"
            ) from exc

        self._torch = torch
        self.sample_rate = sample_rate
        self.device = device
        self._feature_extractor = WhisperFeatureExtractor.from_pretrained(model_name)
        self._model = WhisperModel.from_pretrained(model_name).get_encoder()
        self._model = self._model.to(device).eval()
        self._dim = int(self._model.config.d_model)

    @property
    def output_dim(self) -> int:
        return self._dim

    def encode(self, waveform: Waveform, sample_rate: int) -> EncoderOutput:
        wave = np.asarray(waveform, dtype=np.float64)
        if wave.ndim == 2:
            wave = to_mono(wave)
        if sample_rate != self.sample_rate:
            wave = resample(wave, sample_rate, self.sample_rate)

        inputs = self._feature_extractor(
            wave, sampling_rate=self.sample_rate, return_tensors="pt"
        )
        features = inputs.input_features.to(self.device)
        with self._torch.no_grad():
            hidden = self._model(features).last_hidden_state[0]
        return EncoderOutput(
            features=hidden.cpu().numpy().astype(np.float64),
            frame_rate=_WHISPER_FRAME_RATE,
        )
