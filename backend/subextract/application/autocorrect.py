"""Use case for cleaning, language-filtering, autocorrecting, and consolidating cues."""

from dataclasses import dataclass, field

from .ports import SubtitleCorrector
from ..domain.cleanup import (
    SUPPORTED_LANGUAGES,
    clean_text,
    is_ocr_garbage,
    pick_better_cue_text,
    prepare_text_for_model,
    should_merge_cues,
)
from ..domain.models import Cue


@dataclass(frozen=True)
class AutocorrectChange:
    kind: str  # 'dropped' | 'modified' | 'consolidated' | 'unchanged'
    reason: str
    source_indices: list[int]
    start_ms: int
    end_ms: int
    before_texts: list[str]
    after_text: str | None
    confidence: float = 1.0


@dataclass(frozen=True)
class AutocorrectResult:
    cues: list[Cue]
    plan: list[AutocorrectChange]
    stats: dict[str, int]


@dataclass
class _TrackedCue:
    cue: Cue
    source_indices: list[int]
    before_texts: list[str]
    reasons: list[str] = field(default_factory=list)
    had_overlap: bool = False

    def add_reason(self, reason: str) -> None:
        if reason and reason not in self.reasons:
            self.reasons.append(reason)


def _merge_tracked(items: list[_TrackedCue], merge_reason: str) -> list[_TrackedCue]:
    ordered = sorted((it for it in items if it.cue.text.strip() and it.cue.end_ms > it.cue.start_ms), key=lambda it: (it.cue.start_ms, it.cue.end_ms))
    if not ordered:
        return []
    merged: list[_TrackedCue] = [ordered[0]]
    for curr in ordered[1:]:
        prev = merged[-1]
        if should_merge_cues(prev.cue, curr.cue):
            prev.cue = Cue(
                start_ms=prev.cue.start_ms,
                end_ms=max(prev.cue.end_ms, curr.cue.end_ms),
                text=pick_better_cue_text(prev.cue, curr.cue),
                confidence=max(prev.cue.confidence, curr.cue.confidence),
            )
            prev.source_indices.extend(curr.source_indices)
            prev.before_texts.extend(curr.before_texts)
            prev.had_overlap = prev.had_overlap or curr.had_overlap
            for r in curr.reasons:
                prev.add_reason(r)
            prev.add_reason(merge_reason)
        else:
            start = max(curr.cue.start_ms, prev.cue.end_ms)
            if curr.cue.end_ms > start:
                curr.cue = Cue(start, curr.cue.end_ms, curr.cue.text, curr.cue.confidence)
                merged.append(curr)
    return merged


class AutocorrectSubtitles:
    def __init__(self, corrector: SubtitleCorrector | None = None):
        self.corrector = corrector

    def run(self, cues: list[Cue], target_language: str = 'auto', *, use_model: bool = True) -> list[Cue]:
        return self.run_with_plan(cues, target_language, use_model=use_model).cues

    def run_with_plan(self, cues: list[Cue], target_language: str = 'auto', *, use_model: bool = True) -> AutocorrectResult:
        if target_language not in SUPPORTED_LANGUAGES:
            raise ValueError(f'Idioma no soportado: {target_language}')

        dropped: list[AutocorrectChange] = []
        active: list[_TrackedCue] = []
        will_use_model = bool(use_model and self.corrector is not None)

        for index, cue in enumerate(cues, start=1):
            if cue.end_ms <= cue.start_ms or is_ocr_garbage(cue.text):
                dropped.append(AutocorrectChange(
                    kind='dropped',
                    reason='Basura residual OCR' if cue.end_ms > cue.start_ms else 'Intervalo vacío o inválido',
                    source_indices=[index],
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    before_texts=[cue.text],
                    after_text=None,
                    confidence=cue.confidence,
                ))
                continue

            if will_use_model:
                prepared, has_overlap = prepare_text_for_model(cue.text, target_language)
            else:
                prepared = clean_text(cue.text, target_language)
                has_overlap = prepared != ' '.join(cue.text.split())

            if not prepared:
                dropped.append(AutocorrectChange(
                    kind='dropped',
                    reason='Idioma distinto al objetivo (cartel o texto externo)',
                    source_indices=[index],
                    start_ms=cue.start_ms,
                    end_ms=cue.end_ms,
                    before_texts=[cue.text],
                    after_text=None,
                    confidence=cue.confidence,
                ))
                continue

            reasons = ['Limpieza de texto superpuesto'] if has_overlap else []
            active.append(_TrackedCue(
                cue=Cue(cue.start_ms, cue.end_ms, prepared, cue.confidence),
                source_indices=[index],
                before_texts=[cue.text],
                reasons=reasons,
                had_overlap=has_overlap,
            ))

        consolidated = _merge_tracked(active, 'Consolidación de duplicados/superpuestos')

        if consolidated and will_use_model:
            corrected = self.corrector.correct([item.cue for item in consolidated], target_language)
            by_span = {(c.start_ms, c.end_ms): c for c in corrected}
            surviving: list[_TrackedCue] = []
            for item in consolidated:
                span = (item.cue.start_ms, item.cue.end_ms)
                updated = by_span.get(span)
                if updated is None:
                    dropped.append(AutocorrectChange(
                        kind='dropped',
                        reason='Descartado por modelo (idioma ajeno o ruido)',
                        source_indices=list(item.source_indices),
                        start_ms=item.cue.start_ms,
                        end_ms=item.cue.end_ms,
                        before_texts=list(item.before_texts),
                        after_text=None,
                        confidence=item.cue.confidence,
                    ))
                    continue

                final_text = clean_text(updated.text, target_language)
                if not final_text:
                    dropped.append(AutocorrectChange(
                        kind='dropped',
                        reason='Descartado tras limpieza final',
                        source_indices=list(item.source_indices),
                        start_ms=item.cue.start_ms,
                        end_ms=item.cue.end_ms,
                        before_texts=list(item.before_texts),
                        after_text=None,
                        confidence=item.cue.confidence,
                    ))
                    continue

                if final_text != item.cue.text:
                    item.add_reason(
                        'Recuperación de texto superpuesto y corrección gramatical'
                        if item.had_overlap
                        else 'Corrección gramatical / errores OCR'
                    )
                item.cue = Cue(item.cue.start_ms, item.cue.end_ms, final_text, updated.confidence)
                surviving.append(item)

            final_items = _merge_tracked(surviving, 'Consolidación de bloques consecutivos')
        else:
            final_items = consolidated

        plan: list[AutocorrectChange] = list(dropped)
        final_cues: list[Cue] = []
        for item in final_items:
            final_cues.append(item.cue)
            if len(item.source_indices) > 1:
                kind = 'consolidated'
            elif item.cue.text != item.before_texts[0]:
                kind = 'modified'
            else:
                kind = 'unchanged'
            reason = ' · '.join(item.reasons) if item.reasons else ('Sin cambios' if kind == 'unchanged' else 'Limpieza OCR')
            plan.append(AutocorrectChange(
                kind=kind,
                reason=reason,
                source_indices=list(item.source_indices),
                start_ms=item.cue.start_ms,
                end_ms=item.cue.end_ms,
                before_texts=list(item.before_texts),
                after_text=item.cue.text,
                confidence=item.cue.confidence,
            ))

        plan.sort(key=lambda entry: (entry.source_indices[0], entry.start_ms))
        stats = {
            'before': len(cues),
            'after': len(final_cues),
            'modified': sum(1 for p in plan if p.kind == 'modified'),
            'consolidated': sum(1 for p in plan if p.kind == 'consolidated'),
            'dropped': sum(1 for p in plan if p.kind == 'dropped'),
            'unchanged': sum(1 for p in plan if p.kind == 'unchanged'),
        }
        return AutocorrectResult(cues=final_cues, plan=plan, stats=stats)
