"""Lightweight local LLM subtitle corrector using Qwen2.5-1.5B-Instruct GGUF."""

import os
import re
from threading import Lock

from ..domain.cleanup import SUPPORTED_LANGUAGES, _LATIN_DIACRITIC_NOISE
from ..domain.models import Cue

_LANGUAGE_ENGLISH_NAME = {
    'auto': 'the original language of each line',
    'en': 'English',
    'es': 'Spanish',
    'ja': 'Japanese',
    'zh': 'Chinese',
    'ko': 'Korean',
    'fr': 'French',
    'de': 'German',
    'pt': 'Portuguese',
    'it': 'Italian',
}

_EXAMPLES = {
    'en': [
        ('Fix OCR: (Finally, the train\n結局駅でweはaはte到着してしまった', '(Finally, the train\nwas almost ready.)'),
        ('Fix OCR: Notice③ Come along quickly\n逆に駅Bは、駅Aにa町りmihutesthēを案内する', 'Come along quickly'),
        ('Fix OCR: Meanwhile ł wéwill continue', 'Meanwhile, we will continue.'),
        ('Fix OCR: HeyAreyouready?', 'Hey, are you ready?'),
        ("Fix OCR: That's right I", "That's right I"),
        ('Fix OCR: Come along quickly', 'Come along quickly'),
        ('Fix OCR: SALIDA DE EMERGENCIA', 'DROP'),
    ],
    'es': [
        ('Fix OCR: Nolose, creoquees tarde', 'No lo sé, creo que es tarde.'),
        ('Fix OCR: EXIT ONLY', 'DROP'),
    ],
    'auto': [
        ('Fix OCR: Meanwhile ł wéwill continue', 'Meanwhile, we will continue.'),
        ('Fix OCR: HeyAreyouready?', 'Hey, are you ready?'),
    ],
}


def _clean_ascii_words(text: str) -> list[str]:
    return [
        w.lower()
        for w in re.findall(r"[A-Za-z]{3,}", text)
        if not any(ch in _LATIN_DIACRITIC_NOISE for ch in w)
    ]


def _sanitize_output(raw: str, original: str) -> str:
    text = raw.strip()
    for prefix in ('Fix OCR:', 'Corrected:', 'Output:'):
        if text.lower().startswith(prefix.lower()):
            text = text[len(prefix):].strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ('"', "'"):
        if not (original.startswith(text[0]) and original.endswith(text[0])):
            text = text[1:-1].strip()
    upper = text.upper()
    if upper in ('DROP', '<DROP>', 'NONE', 'EMPTY', '""', "''"):
        return ''
    if len(text) > max(48, len(original) * 2.0):
        return original
    # Guard against adding brand-new words to clean short fragments, while still
    # allowing expansion when the original has obvious OCR diacritic/merged-symbol noise.
    has_ocr_noise = any(
        ch in _LATIN_DIACRITIC_NOISE or ch in '|¦§' or (not ch.isascii() and ch.isalpha())
        for ch in original
    )
    if (
        not has_ocr_noise
        and len(original) >= 6
        and len(text) > len(original) + 12
        and len(text.split()) > len(original.split()) + 2
    ):
        return original
    # Guard against unrelated rewrites or dropped dialogue lines when the original
    # already contains clean target words without OCR corruption.
    orig_words = _clean_ascii_words(original)
    if len(orig_words) >= 3:
        out_lower = text.lower()
        kept = sum(1 for w in orig_words if w in out_lower)
        needed = len(orig_words) * (2 if has_ocr_noise else 3)
        if kept * 4 < needed:
            return original
        if not has_ocr_noise and len(text.split()) + 1 < len(original.split()):
            return original
    return text


class LlamaCorrector:
    def __init__(
        self,
        repo_id: str | None = None,
        filename: str | None = None,
        n_gpu_layers: int = -1,
    ):
        self.repo_id = repo_id or os.getenv('SUBEXTRACT_LLM_REPO', 'Qwen/Qwen2.5-1.5B-Instruct-GGUF')
        self.filename = filename or os.getenv('SUBEXTRACT_LLM_FILE', 'qwen2.5-1.5b-instruct-q4_k_m.gguf')
        self.n_gpu_layers = n_gpu_layers
        self._lock = Lock()
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            from huggingface_hub import hf_hub_download
            from llama_cpp import Llama

            model_path = hf_hub_download(self.repo_id, self.filename)
            self._llm = Llama(
                model_path=model_path,
                n_gpu_layers=self.n_gpu_layers,
                n_ctx=2048,
                n_threads=min(8, os.cpu_count() or 4),
                verbose=False,
            )
        return self._llm

    def _build_prompt(self, target_language: str) -> str:
        lang_name = _LANGUAGE_ENGLISH_NAME.get(target_language, 'the original language')
        if target_language == 'auto':
            return (
                'You are an OCR subtitle proofreader. '
                'Output ONLY the corrected subtitle text keeping its original language, '
                'or DROP if it is unreadable gibberish or pure symbol/number noise. '
                'Fix ONLY typos, missing spaces, and broken punctuation. '
                'Never add new words, complete unfinished lines, translate, or explain.'
            )
        return (
            f'You are an OCR subtitle proofreader for {lang_name} subtitles. '
            f'Sometimes a {lang_name} subtitle is rendered over a foreign background line, leaving foreign characters mixed with fragmented {lang_name} letters. '
            f'Output ONLY the cleaned {lang_name} subtitle text, '
            f'or DROP if there is no {lang_name} dialogue (e.g. standalone foreign signs, pure symbols/numbers, or gibberish). '
            f'Fix typos, missing spaces, and broken punctuation. '
            f'When a cue has valid {lang_name} plus an overlapping mixed line (e.g. unclosed parentheses or cut-off sentence), recover the obscured continuation from the mixed fragments without translating unrelated foreign signs. '
            f'Never explain.'
        )

    def correct(self, cues: list[Cue], target_language: str) -> list[Cue]:
        if target_language not in SUPPORTED_LANGUAGES:
            raise ValueError(f'Idioma no soportado: {target_language}')
        with self._lock:
            llm = self._get_llm()
            system_prompt = self._build_prompt(target_language)
            examples = _EXAMPLES.get(target_language, _EXAMPLES['auto'])
            base_messages = [{'role': 'system', 'content': system_prompt}]
            for user_ex, assistant_ex in examples:
                base_messages.append({'role': 'user', 'content': user_ex})
                base_messages.append({'role': 'assistant', 'content': assistant_ex})

            out: list[Cue] = []
            for cue in cues:
                response = llm.create_chat_completion(
                    messages=[*base_messages, {'role': 'user', 'content': f'Fix OCR: {cue.text}'}],
                    temperature=0.0,
                    max_tokens=min(256, max(48, len(cue.text) * 2)),
                )
                raw = response['choices'][0]['message']['content']
                cleaned = _sanitize_output(raw, cue.text)
                if not cleaned:
                    continue
                out.append(Cue(cue.start_ms, cue.end_ms, cleaned, cue.confidence))
            return out
