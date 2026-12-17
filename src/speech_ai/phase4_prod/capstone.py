"""Chapter 20: End-to-end Voice AI capstone integrating DSP, Diarization, ASR, Multilingual G2P, and Quantized TTS."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch

from speech_ai.common.metrics import real_time_factor
from speech_ai.phase1_dsp.pipeline import vad_energy_zcr, wiener_denoise
from speech_ai.phase1_dsp.spectral import log_mel_spectrogram
from speech_ai.phase1_dsp.waveforms import normalize_audio
from speech_ai.phase2_asr.ctc import TinyCTCEncoder, ctc_greedy_decode
from speech_ai.phase3_tts.acoustic import TinyFastSpeech2
from speech_ai.phase3_tts.text_frontend import PhonemeVocabulary, multilingual_text_to_phonemes
from speech_ai.phase3_tts.vocoder import TinyHiFiGANGenerator
from speech_ai.phase4_prod.diarization import DiarizationTurn, diarize_audio
from speech_ai.phase4_prod.serving import ProductionInferenceMetrics, quantize_model_int8


@dataclass(frozen=True)
class VoicePipelineConfig:
    """Configuration for the unified end-to-end Voice AI capstone system."""

    sample_rate: int = 16000
    enable_denoise: bool = True
    energy_threshold_db: float = -32.0
    num_speakers: int | None = None
    quantize_tts_int8: bool = True
    d_model: int = 64
    n_mels: int = 40


@dataclass(frozen=True)
class CapstoneTrace:
    """Structured end-to-end execution result, latency profile, and audio artifact summary."""

    diarization_turns: list[DiarizationTurn]
    decoded_asr_tokens: list[int]
    response_text: str
    response_phonemes: list[str]
    synthesized_waveform: np.ndarray
    stage_latencies_ms: dict[str, float]
    total_rtf: float
    quantization_stats: dict[str, float]


class EndToEndVoiceCapstone:
    """Unified Voice AI system linking Parts I–V inside one quantized, observable pipeline."""

    def __init__(self, config: VoicePipelineConfig | None = None) -> None:
        self.cfg = config or VoicePipelineConfig()
        torch.manual_seed(42)

        # 1. Compact CTC Acoustic Encoder (Part II)
        self.asr_encoder = TinyCTCEncoder(
            n_mels=self.cfg.n_mels,
            hidden_dim=self.cfg.d_model,
            vocab_size=32,
        )
        self.asr_encoder.eval()

        # 2. Multilingual Frontend -> Acoustic Model -> HiFi-GAN Vocoder (Parts III & IV INT8 quantization)
        seed_tokens = multilingual_text_to_phonemes("speech ai namaste నమస్కారం")
        self.phoneme_vocab = PhonemeVocabulary(seed_tokens)
        acoustic = TinyFastSpeech2(
            vocab_size=max(len(self.phoneme_vocab) + 16, 64),
            n_mels=self.cfg.n_mels,
            d_model=self.cfg.d_model,
        )
        vocoder = TinyHiFiGANGenerator(
            n_mels=self.cfg.n_mels,
            upsample_rates=(4, 4, 2),
            upsample_initial_channel=32,
        )
        acoustic.eval()
        vocoder.eval()

        if self.cfg.quantize_tts_int8:
            self.acoustic_model, self.quant_stats = quantize_model_int8(acoustic)
        else:
            self.acoustic_model = acoustic
            self.quant_stats = {"compression_ratio": 1.0, "layers_quantized": 0.0}
        self.vocoder = vocoder
        self.metrics = ProductionInferenceMetrics()

    def process_turn(
        self,
        raw_audio: np.ndarray,
        response_text: str = "hello speech ai",
    ) -> CapstoneTrace:
        """Run Denoise -> VAD/Diarize -> Mel+CTC -> Multilingual Phonemize -> Acoustic -> Vocoder."""
        sr = self.cfg.sample_rate
        t_start = time.perf_counter()

        # Stage 1: DSP Front-End (Part I)
        t0 = time.perf_counter()
        normed = normalize_audio(raw_audio, target_dbfs=-20.0)
        cleaned = wiener_denoise(normed, sample_rate=sr) if self.cfg.enable_denoise else normed
        _, vad_segs = vad_energy_zcr(cleaned, sample_rate=sr, energy_threshold_db=self.cfg.energy_threshold_db)
        pre_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Speaker Diarization (Part IV / Ch. 16)
        t1 = time.perf_counter()
        turns = diarize_audio(
            cleaned,
            sample_rate=sr,
            num_speakers=self.cfg.num_speakers,
            energy_threshold_db=self.cfg.energy_threshold_db,
        )
        diar_ms = (time.perf_counter() - t1) * 1000.0

        # Stage 3: Acoustic Feature + CTC Greedy Decode (Parts I & II)
        t2 = time.perf_counter()
        mel = log_mel_spectrogram(cleaned, sample_rate=sr, n_mels=self.cfg.n_mels)
        if mel.shape[1] == 0:
            decoded_tokens: list[int] = []
        else:
            with torch.no_grad():
                mel_t = torch.from_numpy(mel).unsqueeze(0)  # (1, n_mels, T)
                log_p = self.asr_encoder(mel_t)[:, 0, :]  # (T', vocab)
                decoded_tokens = ctc_greedy_decode(log_p, blank_id=0)
        asr_ms = (time.perf_counter() - t2) * 1000.0

        # Stage 4: Multilingual Text Normalization + G2P + Quantized Neural TTS (Parts III, IV & V)
        t3 = time.perf_counter()
        phonemes = multilingual_text_to_phonemes(response_text)
        phon_ids = self.phoneme_vocab.encode(phonemes) or [1]
        with torch.no_grad():
            ids_t = torch.tensor([phon_ids], dtype=torch.long)
            mel_syn = self.acoustic_model(ids_t)["mel"]  # (1, n_mels, T_mel)
            wav_t = self.vocoder(mel_syn)  # (1, 1, T_wav)
            syn_wav = wav_t.squeeze().cpu().numpy().astype(np.float32)
        tts_ms = (time.perf_counter() - t3) * 1000.0

        total_sec = time.perf_counter() - t_start
        audio_sec = max(len(raw_audio) / float(sr), 1e-6)
        rtf = real_time_factor(total_sec, audio_sec)
        self.metrics.record_success(audio_sec=audio_sec, latency_ms=total_sec * 1000.0)

        return CapstoneTrace(
            diarization_turns=turns,
            decoded_asr_tokens=decoded_tokens,
            response_text=response_text,
            response_phonemes=phonemes,
            synthesized_waveform=syn_wav,
            stage_latencies_ms={
                "preprocess_ms": round(pre_ms, 3),
                "diarization_ms": round(diar_ms, 3),
                "asr_ms": round(asr_ms, 3),
                "tts_ms": round(tts_ms, 3),
                "vad_segments": float(len(vad_segs)),
            },
            total_rtf=round(rtf, 4),
            quantization_stats=self.quant_stats,
        )
