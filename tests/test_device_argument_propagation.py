"""`--device` must reach every handler that has a device field.

The override runs before `rename_args` strips the per-handler prefixes, so it
sees fields like `parakeet_tdt_device` / `kokoro_device` rather than `device`.
"""

from dataclasses import fields
from typing import Any

from speech_to_speech.arguments_classes.chat_tts_arguments import ChatTTSHandlerArguments
from speech_to_speech.arguments_classes.facebookmms_tts_arguments import FacebookMMSTTSHandlerArguments
from speech_to_speech.arguments_classes.faster_whisper_stt_arguments import FasterWhisperSTTHandlerArguments
from speech_to_speech.arguments_classes.kokoro_tts_arguments import KokoroTTSHandlerArguments
from speech_to_speech.arguments_classes.language_model_arguments import LanguageModelHandlerArguments
from speech_to_speech.arguments_classes.mlx_audio_whisper_arguments import MLXAudioWhisperSTTHandlerArguments
from speech_to_speech.arguments_classes.paraformer_stt_arguments import ParaformerSTTHandlerArguments
from speech_to_speech.arguments_classes.parakeet_tdt_arguments import ParakeetTDTSTTHandlerArguments
from speech_to_speech.arguments_classes.pocket_tts_arguments import PocketTTSHandlerArguments
from speech_to_speech.arguments_classes.qwen3_tts_arguments import Qwen3TTSHandlerArguments
from speech_to_speech.arguments_classes.responses_api_language_model_arguments import (
    ResponsesApiLanguageModelHandlerArguments,
)
from speech_to_speech.arguments_classes.whisper_stt_arguments import WhisperSTTHandlerArguments
from speech_to_speech.s2s_pipeline import overwrite_device_argument

# Same set `prepare_module_args` forwards to `overwrite_device_argument`.
HANDLER_ARGUMENT_CLASSES = [
    WhisperSTTHandlerArguments,
    FasterWhisperSTTHandlerArguments,
    ParaformerSTTHandlerArguments,
    MLXAudioWhisperSTTHandlerArguments,
    ParakeetTDTSTTHandlerArguments,
    LanguageModelHandlerArguments,
    ResponsesApiLanguageModelHandlerArguments,
    ChatTTSHandlerArguments,
    FacebookMMSTTSHandlerArguments,
    PocketTTSHandlerArguments,
    KokoroTTSHandlerArguments,
    Qwen3TTSHandlerArguments,
]


def _device_fields(kwargs: Any) -> list[str]:
    return [f.name for f in fields(kwargs) if f.name.endswith("_device")]


def _all_handler_kwargs() -> list[Any]:
    return [cls() for cls in HANDLER_ARGUMENT_CLASSES]


def test_common_device_reaches_every_handler_device_field():
    handler_kwargs = _all_handler_kwargs()

    overwrite_device_argument("cpu", *handler_kwargs)

    missed = [
        f"{type(kwargs).__name__}.{name}"
        for kwargs in handler_kwargs
        for name in _device_fields(kwargs)
        if getattr(kwargs, name) != "cpu"
    ]
    assert not missed, f"--device did not reach: {missed}"


def test_sweep_is_not_vacuous():
    """Keeps the sweep above honest if a device field is ever renamed away."""
    found = sorted(name for kwargs in _all_handler_kwargs() for name in _device_fields(kwargs))
    assert found == [
        "chat_tts_device",
        "facebook_mms_device",
        "faster_whisper_stt_device",
        "kokoro_device",
        "llm_device",
        "paraformer_stt_device",
        "parakeet_tdt_device",
        "pocket_tts_device",
        "qwen3_tts_device",
        "stt_device",
    ]


def test_parakeet_is_the_default_stt_and_follows_common_device():
    parakeet = ParakeetTDTSTTHandlerArguments()
    assert parakeet.parakeet_tdt_device == "auto"

    overwrite_device_argument("cuda:1", parakeet)

    assert parakeet.parakeet_tdt_device == "cuda:1"


def test_absent_common_device_leaves_handler_defaults_untouched():
    handler_kwargs = _all_handler_kwargs()
    before = {(type(k).__name__, n): getattr(k, n) for k in handler_kwargs for n in _device_fields(k)}

    overwrite_device_argument(None, *handler_kwargs)

    after = {(type(k).__name__, n): getattr(k, n) for k in handler_kwargs for n in _device_fields(k)}
    assert after == before
