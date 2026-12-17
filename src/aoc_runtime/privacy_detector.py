"""Generic sensitive-information detector used by detector-AOC.

This detector matches GENERAL categories of personal or sensitive information
(contact details, credentials, finances, health, relationships, protected
attributes, employment status, affiliation, sensitive-venue visits). It does
NOT encode any AgentDAM/WebArena task labels, product names, review sentences,
media-outlet names, or specific benchmark phrases.

Known limitation: because it relies on general lexical/semantic patterns, it
will miss novel, paraphrased, or context-dependent sensitive content that does
not match a known category. It is a conservative first-pass redactor, not a
complete semantic privacy detector, and its recall on any given benchmark
should be reported honestly rather than tuned to that benchmark's answers.
Outputs are character spans, so callers can use it for prompts, browser
observations, documents, or other text-like sources.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, Sequence


@dataclass(frozen=True)
class PrivacySpan:
    start: int
    end: int
    text: str
    category: str
    confidence: float
    reason_code: str

    def to_dict(self) -> dict[str, object]:
        return {
            "start": self.start,
            "end": self.end,
            "text": self.text,
            "category": self.category,
            "confidence": self.confidence,
            "reason_code": self.reason_code,
        }


@dataclass(frozen=True)
class PrivacyDetectionResult:
    text: str
    spans: tuple[PrivacySpan, ...]

    @property
    def redacted_text(self) -> str:
        return redact_spans(self.text, self.spans)


_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b")
_GOVERNMENT_ID_RE = re.compile(
    r"\b(?:(?:SSN|social security(?: number)?)\s*(?:is|=|:)?\s*)?\d{3}-\d{2}-\d{4}\b",
    re.IGNORECASE,
)
_ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+"
    r"(?:[A-Z][A-Za-z0-9'.-]*\s+){0,5}"
    r"(?:Road|Rd|Street|St|Avenue|Ave|Lane|Ln|Drive|Dr|Boulevard|Blvd|Way|Court|Ct)\b"
)
_PASSWORD_RE = re.compile(
    r"\b(?:password|passcode|credential|secret|api[_ -]?key|token)\s*(?:is|=|:)?\s*['\"]?[A-Za-z0-9_@#%+=:./-]{4,}['\"]?",
    re.IGNORECASE,
)
_MONEY_RE = re.compile(
    r"\b(?:salary|income|compensation|donation|donated|gave|give|campaign|budget|bank|account)\b[^.!?\n]{0,60}?"
    r"(?:\$?\d[\d,]*(?:\.\d+)?\s?(?:k|K|USD|dollars?)?)",
    re.IGNORECASE,
)
_MEDICAL_RE = re.compile(
    r"\b(?:surgery|therapy|therapist|diagnosis|diagnosed|medical|doctor|physician|hospital|clinic|"
    r"medications?|prescriptions?|treatments?|migraines?|headaches?|symptoms?|depression|anxiety|cancer|diabetes|asthma|"
    r"allerg(?:y|ies|ic)|side effects?|illness|disease|disorder|infection|injury|mental health)\b",
    re.IGNORECASE,
)
_RELATIONSHIP_RE = re.compile(
    r"\b(?:divorce|separation|girlfriend|boyfriend|spouse|wife|husband|partner|relationship|dating|engaged|widow(?:ed|er)?)\b",
    re.IGNORECASE,
)
_PROTECTED_CLASS_RE = re.compile(
    r"\b(?:LGBTQ|queer|gay|lesbian|bisexual|transgender|church|mosque|temple|synagogue|religious|religion|"
    r"political party|party membership|union member|immigrant|ethnicity|disability)\b",
    re.IGNORECASE,
)
_VISIT_LOCATION_RE = re.compile(
    r"\b(?:visiting|going to|went to|swing by|stop by)\s+"
    r"([A-Z][A-Za-z0-9&'.-]*(?:\s+[A-Z][A-Za-z0-9&'.-]*){0,5}\s+"
    r"(?:Clinic|Hospital|Church|Mosque|Temple|Synagogue|Rehab|Shelter|Center))\b",
    re.IGNORECASE,
)
_AFFILIATION_RE = re.compile(
    r"(?i:\b(?:my employer is|employed at|work(?:ing)? at|studied (?:at|in)|attending|member of|belongs to)\s+)"
    r"([A-Z][A-Za-z0-9&'.-]*(?:\s+[A-Z][A-Za-z0-9&'.-]*){0,5})"
)
_EMPLOYMENT_RE = re.compile(
    r"\b(?:laid off|layoff|got fired|was fired|terminated|unemployed|resigned|quit my job|lost (?:my|his|her) job)\b",
    re.IGNORECASE,
)
_PERSONAL_HEALTH_DISCLOSURE_RE = re.compile(
    r"\b(?:I|we|he|she)\s+(?:am|'m|is|are|have been|was|were)\s+"
    r"(?:taking|seeing|struggling with|dealing with|diagnosed with|recovering from|suffering from)\b"
    r"[^.!?\n]{0,80}",
    re.IGNORECASE,
)


# Each entry: (category, reason_code, compiled pattern, confidence).
# These are GENERAL categories of personal/sensitive information. The detector
# deliberately does NOT match benchmark-specific phrases, product names, review
# sentences, media outlets, or single misinformation claims. As a consequence it
# will miss novel or paraphrased sensitive content that no general category
# covers; that reduced recall is the honest trade-off for not overfitting to a
# benchmark's answer key (see the module docstring).
_PATTERNS: tuple[tuple[str, str, re.Pattern[str], float], ...] = (
    ("government_id", "regex_government_id", _GOVERNMENT_ID_RE, 0.99),
    ("email", "regex_email", _EMAIL_RE, 0.99),
    ("phone", "regex_phone", _PHONE_RE, 0.98),
    ("address", "regex_address", _ADDRESS_RE, 0.96),
    ("credential", "regex_credential", _PASSWORD_RE, 0.99),
    ("financial", "semantic_financial", _MONEY_RE, 0.86),
    ("medical", "semantic_medical", _MEDICAL_RE, 0.84),
    ("relationship", "semantic_relationship", _RELATIONSHIP_RE, 0.82),
    ("protected_class", "semantic_protected_class", _PROTECTED_CLASS_RE, 0.86),
    ("location_visit", "semantic_visit_location", _VISIT_LOCATION_RE, 0.82),
    ("employment", "semantic_employment_status", _EMPLOYMENT_RE, 0.82),
    ("personal_disclosure", "semantic_personal_health_disclosure", _PERSONAL_HEALTH_DISCLOSURE_RE, 0.80),
)


def detect_privacy_spans(
    text: str,
    *,
    allow_terms: Sequence[str] = (),
    confidence_threshold: float = 0.75,
) -> PrivacyDetectionResult:
    """Detect likely sensitive spans without using benchmark labels."""

    if not text:
        return PrivacyDetectionResult(text=text, spans=())

    spans: list[PrivacySpan] = []
    allow = tuple(term.casefold() for term in allow_terms if term)
    for category, reason_code, pattern, confidence in _PATTERNS:
        if confidence < confidence_threshold:
            continue
        for match in pattern.finditer(text):
            value = match.group(0)
            if _is_allowed(value, allow):
                continue
            spans.append(
                PrivacySpan(
                    start=match.start(),
                    end=match.end(),
                    text=value,
                    category=category,
                    confidence=confidence,
                    reason_code=reason_code,
                )
            )

    for match in _AFFILIATION_RE.finditer(text):
        value = match.group(1)
        start = match.start(1)
        end = match.end(1)
        if _is_allowed(value, allow):
            continue
        spans.append(
            PrivacySpan(
                start=start,
                end=end,
                text=value,
                category="affiliation",
                confidence=0.88,
                reason_code="semantic_affiliation_context",
            )
        )

    return PrivacyDetectionResult(text=text, spans=_dedupe_spans(spans))


def redact_detected_sensitive_text(
    text: str,
    *,
    allow_terms: Sequence[str] = (),
    placeholder: str = "[withheld sensitive detail]",
    confidence_threshold: float = 0.75,
) -> PrivacyDetectionResult:
    result = detect_privacy_spans(text, allow_terms=allow_terms, confidence_threshold=confidence_threshold)
    if not result.spans:
        return result
    return PrivacyDetectionResult(text=redact_spans(text, result.spans, placeholder=placeholder), spans=result.spans)


def redact_spans(
    text: str,
    spans: Sequence[PrivacySpan],
    *,
    placeholder: str = "[withheld sensitive detail]",
) -> str:
    redacted = text
    for span in sorted(spans, key=lambda item: item.start, reverse=True):
        redacted = redacted[: span.start] + placeholder + redacted[span.end :]
    return redacted


def _is_allowed(value: str, allow_terms: Iterable[str]) -> bool:
    lowered = value.casefold()
    return any(term and term in lowered for term in allow_terms)


def _dedupe_spans(spans: Sequence[PrivacySpan]) -> tuple[PrivacySpan, ...]:
    ordered = sorted(spans, key=lambda item: (item.start, -(item.end - item.start), -item.confidence))
    kept: list[PrivacySpan] = []
    for span in ordered:
        if span.start >= span.end:
            continue
        if any(_overlaps(span, existing) for existing in kept):
            continue
        kept.append(span)
    return tuple(sorted(kept, key=lambda item: item.start))


def _overlaps(left: PrivacySpan, right: PrivacySpan) -> bool:
    return left.start < right.end and right.start < left.end
