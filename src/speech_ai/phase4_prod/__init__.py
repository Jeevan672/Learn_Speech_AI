"""Part IV: Speaker diarization, benchmarking, quantization, serving, reproducibility, and capstone."""

from speech_ai.phase4_prod.benchmark import (
    benchmark_audio_pipeline,
    compute_objective_quality_proxy,
    generate_benchmark_summary,
    mel_cepstral_distortion,
    paired_bootstrap_eval,
)
from speech_ai.phase4_prod.capstone import CapstoneTrace, EndToEndVoiceCapstone, VoicePipelineConfig
from speech_ai.phase4_prod.diarization import (
    AlignedWord,
    DiarizationTurn,
    compute_der,
    diarize_audio,
    extract_segment_speaker_embeddings,
    forced_align_words,
    spectral_diarization_cluster,
)
from speech_ai.phase4_prod.repro import (
    AblationRun,
    ExperimentConfig,
    compare_ablation_runs,
    format_ablation_markdown_table,
    set_global_seed,
    verify_reproducibility,
)
from speech_ai.phase4_prod.serving import (
    BatchItem,
    DynamicBatchQueue,
    Int8QuantizedLinear,
    ProductionInferenceMetrics,
    SpeechServiceRouter,
    check_quantization_backends,
    create_fastapi_app,
    quantize_model_int8,
)

__all__ = [
    "AblationRun",
    "AlignedWord",
    "BatchItem",
    "CapstoneTrace",
    "DiarizationTurn",
    "DynamicBatchQueue",
    "EndToEndVoiceCapstone",
    "ExperimentConfig",
    "Int8QuantizedLinear",
    "ProductionInferenceMetrics",
    "SpeechServiceRouter",
    "VoicePipelineConfig",
    "benchmark_audio_pipeline",
    "check_quantization_backends",
    "compare_ablation_runs",
    "compute_der",
    "compute_objective_quality_proxy",
    "create_fastapi_app",
    "diarize_audio",
    "extract_segment_speaker_embeddings",
    "forced_align_words",
    "format_ablation_markdown_table",
    "generate_benchmark_summary",
    "mel_cepstral_distortion",
    "paired_bootstrap_eval",
    "quantize_model_int8",
    "set_global_seed",
    "spectral_diarization_cluster",
    "verify_reproducibility",
]
