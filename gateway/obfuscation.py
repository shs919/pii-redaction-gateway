"""Obfuscation-aware recognizers: catch personal information written to dodge simple patterns.

Instead of rewriting the prompt (which would shift every character position), these
recognizers match the disguised form directly in the original text, so redaction and
restoration still work on exact offsets.

  ObfuscatedNumberRecognizer  digits written as words, split by "then", dots, slashes, commas
                              ("one three zero, six nine two, ..."); the recovered digit string is
                              classified as SIN / health number / credit card by length + Luhn check,
                              or as a phone number when words were used and it is a valid NANP number
  ObfuscatedEmailRecognizer   "jane dot doe at gmail dot com", "jane [at] gmail [dot] com", "jane @ gmail.com"
  SpacedPostalCodeRecognizer  "N 2 L 3 G 1"

PHONE_SHAPE_FILTER (used by the gateway) drops "phone numbers" grouped 4-3-3, a shape North
American phone numbers never take but health-card-like ticket numbers do.
"""
import re
from typing import List, Optional

from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult

from .recognizers import luhn_valid

WORD_DIGITS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine".split())}
WORD_DIGITS["oh"] = "0"

_TOK = r"(?:\d+|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|oh)\b)"
_SEP = r"(?:[ \t,./\\\-–]*(?:\b(?:then|and|dash)\b[ \t,./\\\-–]*)?)"
_RUN = re.compile(rf"{_TOK}(?:{_SEP}{_TOK})*", re.IGNORECASE)


def _digits_of(run: str) -> tuple[str, bool]:
    out, used_words = [], False
    for tok in re.findall(r"\d+|[A-Za-z]+", run):
        if tok.isdigit():
            out.append(tok)
        elif tok.lower() in WORD_DIGITS:
            out.append(WORD_DIGITS[tok.lower()])
            used_words = True
    return "".join(out), used_words


def _nanp_valid(d: str) -> bool:
    if len(d) == 11 and d[0] == "1":
        d = d[1:]
    return len(d) == 10 and d[0] in "23456789" and d[3] in "23456789"


class ObfuscatedNumberRecognizer(EntityRecognizer):
    ENTITIES = ["CA_SIN", "CA_OHIP", "CREDIT_CARD", "PHONE_NUMBER"]

    def __init__(self):
        super().__init__(supported_entities=self.ENTITIES, name="ObfuscatedNumberRecognizer",
                         supported_language="en")

    def load(self):
        pass

    def analyze(self, text: str, entities: List[str], nlp_artifacts=None) -> List[RecognizerResult]:
        results = []
        for m in _RUN.finditer(text):
            digits, used_words = _digits_of(m.group())
            label = None
            if len(digits) == 9 and digits[0] not in "08" and luhn_valid(digits):
                label = "CA_SIN"
            elif len(digits) == 10 and luhn_valid(digits) and not _nanp_valid(digits):
                label = "CA_OHIP"
            elif len(digits) == 16 and luhn_valid(digits):
                label = "CREDIT_CARD"
            elif used_words and _nanp_valid(digits):
                label = "PHONE_NUMBER"
            elif len(digits) == 10 and luhn_valid(digits):
                label = "CA_OHIP"  # Luhn-valid 10 digits that also look like a phone number
            if label and label in entities:
                start, end = m.start(), m.end()
                # trailing separators are not part of the value
                while end > start and not text[end - 1].isalnum():
                    end -= 1
                results.append(RecognizerResult(label, start, end, 0.65))
        return results


_AT = r"(?:\s*@\s*|\s*[\[(]\s*at\s*[\])]\s*|\s+at\s+)"
_DOT = r"(?:\.|\s*[\[(]\s*dot\s*[\])]\s*|\s+dot\s+)"
_TLD = r"(?:com|ca|org|net|edu|gov|io|co|info|biz)"


class ObfuscatedEmailRecognizer(PatternRecognizer):
    PATTERNS = [Pattern(
        "OBFUSCATED_EMAIL",
        rf"\b[A-Za-z0-9_+\-]+(?:{_DOT}[A-Za-z0-9_+\-]+)*{_AT}[A-Za-z0-9\-]+(?:{_DOT}[A-Za-z0-9\-]+)*{_DOT}{_TLD}\b",
        0.6)]

    def __init__(self):
        super().__init__(supported_entity="EMAIL_ADDRESS", patterns=self.PATTERNS,
                         supported_language="en", name="ObfuscatedEmailRecognizer")

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        # Plain emails are handled by Presidio's own recognizer; only claim disguised ones.
        return None if re.search(r"\s|\[|\(", pattern_text) else False


class SpacedPostalCodeRecognizer(PatternRecognizer):
    PATTERNS = [Pattern("SPACED_POSTAL",
                        r"\b[ABCEGHJ-NPRSTVXY]\s[0-9]\s[ABCEGHJ-NPRSTV-Z]\s[0-9]\s[ABCEGHJ-NPRSTV-Z]\s[0-9]\b",
                        0.6)]

    def __init__(self):
        super().__init__(supported_entity="CA_POSTAL_CODE", patterns=self.PATTERNS,
                         supported_language="en", name="SpacedPostalCodeRecognizer")


def obfuscation_recognizers():
    return [ObfuscatedNumberRecognizer(), ObfuscatedEmailRecognizer(), SpacedPostalCodeRecognizer()]


def phone_shape_ok(value: str) -> bool:
    """False for digit groupings North American phone numbers never use (4-3-3, 4-4-...)."""
    groups = [len(g) for g in re.findall(r"\d+", value)]
    return not (len(groups) >= 2 and groups[0] == 4)
