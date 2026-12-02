"""Deterministic OCR garbage cleanup, language-script filtering, and cue consolidation."""

from difflib import SequenceMatcher
import re
import unicodedata

from .models import Cue, SUPPORTED_LANGUAGES

_LATIN_LANGUAGES = frozenset({'en', 'es', 'fr', 'de', 'pt', 'it'})
_CJK_PUNCT = frozenset('「」『』【】〈〉《》〔〕（）()［］[]、。・，．：；！？…〜ー①②③④⑤⑥⑦⑧⑨⑩●○◎◆◇■□▲△▼▽★☆※〒々〆〇')
_LATIN_DIACRITIC_NOISE = frozenset('āēīōūĀĒĪŌŪıłŁęąśźżćń')
_SHORT_LATIN_WORDS = frozenset({
    'no', 'ok', 'hi', 'oh', 'ah', 'ha', 'go', 'so', 'do', 'to', 'me', 'my', 'we', 'he',
    'in', 'on', 'at', 'by', 'up', 'if', 'or', 'of', 'is', 'it', 'be', 'am', 'an', 'as',
    'sí', 'si', 'ya', 'yo', 'tu', 'tú', 'él', 'el', 'la', 'lo', 'le', 'se', 'me', 'te',
    'de', 'en', 'un', 'es', 'va', 've', 'di', 'vi', 'fe', 'ni', 'o', 'y', 'a',
})


def _script_kind(ch: str) -> str:
    if not ch.isalpha():
        return 'other'
    if 'A' <= ch <= 'Z' or 'a' <= ch <= 'z':
        return 'ascii_latin'
    name = unicodedata.name(ch, '')
    if 'LATIN' in name:
        return 'ext_latin'
    if 'HIRAGANA' in name or 'KATAKANA' in name:
        return 'kana'
    if 'CJK' in name:
        return 'cjk'
    if 'HANGUL' in name:
        return 'hangul'
    return 'other_alpha'


def is_ocr_garbage(text: str) -> bool:
    """Return True when text contains only symbols, isolated digits, or stray 1-char noise."""
    cleaned = ' '.join(text.split())
    if not cleaned:
        return True
    letters = [ch for ch in cleaned if ch.isalpha()]
    if not letters:
        return True
    if len(letters) == 1 and _script_kind(letters[0]) in ('ascii_latin', 'ext_latin'):
        return len(cleaned) <= 2
    if all(ch in _LATIN_DIACRITIC_NOISE for ch in letters) and len(letters) <= 3:
        return True
    return False


def _strip_edge_isolated_tokens(text: str) -> str:
    tokens = text.split()
    while tokens and len(tokens[0]) == 1 and tokens[0].isalpha() and tokens[0].lower() not in ('i', 'a', 'y', 'o'):
        tokens.pop(0)
    while tokens and len(tokens[-1]) == 1 and tokens[-1].isalpha():
        tokens.pop()
    return ' '.join(tokens)


def _is_valid_mixed_segment(segment: str) -> bool:
    letters = [ch for ch in segment if ch.isalpha()]
    if len(letters) < 6:
        return False
    diacritic_noise = sum(1 for ch in letters if ch in _LATIN_DIACRITIC_NOISE)
    if diacritic_noise > 2 and diacritic_noise * 3 > len(letters):
        return False
    words = re.findall(r"[A-Za-zÀ-ÿ']+", segment)
    clean_words = [
        w for w in words
        if len(w) >= 2 and not any(ch in _LATIN_DIACRITIC_NOISE for ch in w)
    ]
    ascii_letters = sum(1 for ch in segment if 'A' <= ch <= 'Z' or 'a' <= ch <= 'z')
    return len(clean_words) >= 2 or ascii_letters >= 10


def _clean_latin_line(line: str) -> str:
    kinds = [_script_kind(ch) for ch in line]
    latin = sum(1 for k in kinds if k in ('ascii_latin', 'ext_latin'))
    non_latin = sum(1 for k in kinds if k in ('kana', 'cjk', 'hangul', 'other_alpha'))
    if latin == 0:
        return ''
    if non_latin == 0:
        return ' '.join(line.split())

    # Split into contiguous non-CJK islands so scattered OCR letters in foreign
    # signs (e.g. "看板AとBが...") cannot combine into fake Latin phrases.
    segments: list[str] = []
    current: list[str] = []
    for ch, kind in zip(line, kinds):
        if kind in ('kana', 'cjk', 'hangul', 'other_alpha') or ch in _CJK_PUNCT:
            if current:
                part = _strip_edge_isolated_tokens(' '.join(''.join(current).split()))
                if _is_valid_mixed_segment(part):
                    segments.append(part)
                current = []
        else:
            current.append(ch)
    if current:
        part = _strip_edge_isolated_tokens(' '.join(''.join(current).split()))
        if _is_valid_mixed_segment(part):
            segments.append(part)

    collapsed = ' '.join(segments)
    return '' if is_ocr_garbage(collapsed) else collapsed


def _clean_cjk_line(line: str, target_language: str) -> str:
    kinds = [_script_kind(ch) for ch in line]
    if target_language == 'ja':
        target_count = sum(1 for k in kinds if k in ('kana', 'cjk'))
    elif target_language == 'zh':
        target_count = sum(1 for k in kinds if k == 'cjk')
    else:
        target_count = sum(1 for k in kinds if k == 'hangul')
    if target_count == 0:
        return ''
    return ' '.join(line.split())


def clean_text(text: str, target_language: str = 'auto') -> str:
    """Clean OCR noise and drop non-target-script lines when a target language is set."""
    if target_language not in SUPPORTED_LANGUAGES:
        raise ValueError(f'Idioma no soportado: {target_language}')
    kept: list[str] = []
    for raw_line in text.splitlines():
        line = ' '.join(raw_line.split())
        if not line:
            continue
        if target_language in _LATIN_LANGUAGES:
            cleaned = _clean_latin_line(line)
        elif target_language in ('ja', 'zh', 'ko'):
            cleaned = _clean_cjk_line(line, target_language)
        else:
            cleaned = line
        if cleaned and not is_ocr_garbage(cleaned):
            kept.append(cleaned)
    result = '\n'.join(kept)
    return '' if is_ocr_garbage(result) else result


def prepare_text_for_model(text: str, target_language: str = 'auto') -> tuple[str, bool]:
    """Keep mixed overlapped lines alongside valid target lines for LLM recovery.

    Returns (prepared_text, has_overlap_hint). Pure foreign cues still return ('', False)
    so the LLM never translates standalone background signs.
    """
    if target_language not in SUPPORTED_LANGUAGES:
        raise ValueError(f'Idioma no soportado: {target_language}')
    if target_language not in _LATIN_LANGUAGES:
        return clean_text(text, target_language), False

    raw_lines = [' '.join(line.split()) for line in text.splitlines() if line.strip()]
    cleaned_lines = [_clean_latin_line(line) for line in raw_lines]
    valid_lines = [line for line in cleaned_lines if line and not is_ocr_garbage(line)]
    if not valid_lines:
        return '', False

    out_lines: list[str] = []
    has_overlap = False
    for raw, cleaned in zip(raw_lines, cleaned_lines):
        if cleaned and not is_ocr_garbage(cleaned):
            if cleaned != raw:
                has_overlap = True
            out_lines.append(cleaned)
            continue
        kinds = [_script_kind(ch) for ch in raw]
        latin = sum(1 for k in kinds if k in ('ascii_latin', 'ext_latin'))
        non_latin = sum(1 for k in kinds if k in ('kana', 'cjk', 'hangul', 'other_alpha'))
        if latin >= 2 and non_latin > 0:
            has_overlap = True
            out_lines.append(raw)
    return '\n'.join(out_lines), has_overlap


def _cmp_norm(text: str) -> str:
    lowered = ' '.join(text.lower().split())
    stripped = re.sub(r'[^\w\s]', '', lowered)
    return ' '.join(stripped.split())


def should_merge_cues(prev: Cue, curr: Cue, max_gap_ms: int = 250) -> bool:
    if curr.start_ms - prev.end_ms > max_gap_ms:
        return False
    a = _cmp_norm(prev.text)
    b = _cmp_norm(curr.text)
    if not a or not b:
        return False
    if a == b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    if len(shorter) >= 6 and shorter in longer:
        short_dur = min(prev.end_ms - prev.start_ms, curr.end_ms - curr.start_ms)
        if len(shorter) / len(longer) >= 0.45 or short_dur <= 450:
            return True
    if len(shorter) >= 10 and SequenceMatcher(None, a, b, autojunk=False).ratio() >= 0.86:
        return True
    return False


def pick_better_cue_text(a: Cue, b: Cue) -> str:
    na, nb = _cmp_norm(a.text), _cmp_norm(b.text)
    if na != nb and len(na) != len(nb):
        return a.text if len(na) > len(nb) else b.text
    if len(a.text) != len(b.text) and abs(a.confidence - b.confidence) < 0.05:
        return a.text if len(a.text) > len(b.text) else b.text
    return a.text if a.confidence >= b.confidence else b.text


def consolidate_cues(cues: list[Cue], max_gap_ms: int = 250) -> list[Cue]:
    """Merge adjacent duplicate or fragmented cues while preserving valid SRT order."""
    ordered = sorted((c for c in cues if c.text.strip() and c.end_ms > c.start_ms), key=lambda c: (c.start_ms, c.end_ms))
    if not ordered:
        return []
    merged: list[Cue] = [ordered[0]]
    for curr in ordered[1:]:
        prev = merged[-1]
        if should_merge_cues(prev, curr, max_gap_ms):
            merged[-1] = Cue(
                start_ms=prev.start_ms,
                end_ms=max(prev.end_ms, curr.end_ms),
                text=pick_better_cue_text(prev, curr),
                confidence=max(prev.confidence, curr.confidence),
            )
        else:
            start = max(curr.start_ms, prev.end_ms)
            if curr.end_ms > start:
                merged.append(Cue(start_ms=start, end_ms=curr.end_ms, text=curr.text, confidence=curr.confidence))
    return merged
