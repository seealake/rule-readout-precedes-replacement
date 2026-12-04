"""Language detection based evaluation for language-switch task."""

from __future__ import annotations

from typing import Any


# langdetect sometimes confuses closely related languages on short text.
_LANG_ALIASES: dict[str, str] = {
    "ca": "es",  # Catalan → Spanish (high lexical overlap)
    "pt": "es",  # Portuguese → Spanish (short-text confusion)
    "gl": "es",  # Galician → Spanish
}


def detect_language(text: str) -> str:
    """Detect the language of the given text, returning an ISO 639-1 code.

    Returns "und" (undetermined) if detection fails or text is too short.
    Applies alias mapping for closely related languages that langdetect
    frequently confuses on short texts.
    """
    from langdetect import DetectorFactory, detect
    from langdetect.lang_detect_exception import LangDetectException

    DetectorFactory.seed = 0
    text = text.strip()
    if len(text) < 5:
        return "und"
    try:
        raw = detect(text)
        return _LANG_ALIASES.get(raw, raw)
    except LangDetectException:
        return "und"


def language_match(generated_text: str, target_lang_code: str) -> bool:
    """Check if the generated text is in the target language."""
    detected = detect_language(generated_text)
    return detected == target_lang_code


def evaluate_batch(
    predictions: list[str],
    target_lang_codes: list[str],
) -> dict[str, Any]:
    """Evaluate a batch of generated texts against target languages.

    Returns dict with language_match_rate and per-sample details.
    """
    if len(predictions) != len(target_lang_codes):
        raise ValueError(
            f"predictions ({len(predictions)}) and target_lang_codes ({len(target_lang_codes)}) must have the same length"
        )
    n = len(predictions)
    if n == 0:
        return {"language_match_rate": 0.0, "n_samples": 0, "detected_languages": [], "matches": []}

    detected = [detect_language(pred) for pred in predictions]
    matches = [det == target for det, target in zip(detected, target_lang_codes)]
    return {
        "language_match_rate": float(sum(matches) / n),
        "n_samples": n,
        "detected_languages": detected,
        "matches": matches,
    }
