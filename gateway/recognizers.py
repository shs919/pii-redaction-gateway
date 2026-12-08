"""Custom Presidio recognizers for Canadian identifiers and street addresses.

Presidio compiles patterns case-insensitively, so postal codes also match in
lower case (n2l 3g1). Parts that must stay case-sensitive use (?-i:...).

Each numeric recognizer matches the format with a regular expression and then
confirms it with the Luhn (MOD 10) check digit, which both the SIN and the
Ontario health number use. Numbers that merely look like an identifier (order
numbers, ticket numbers) fail the checksum and are not redacted.
"""
import re
from typing import Optional

from presidio_analyzer import Pattern, PatternRecognizer


def luhn_valid(number: str) -> bool:
    digits = [int(c) for c in re.sub(r"\D", "", number)]
    if len(digits) < 2:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


class CaSinRecognizer(PatternRecognizer):
    """Canadian Social Insurance Number: 9 digits, often grouped 3-3-3, Luhn-valid."""

    PATTERNS = [Pattern("CA_SIN", r"(?<![\d-])\d{3}[ -]?\d{3}[ -]?\d{3}(?![\d-])", 0.4)]
    CONTEXT = ["sin", "social insurance", "insurance number", "nas", "employee", "payroll", "t4", "cra"]

    def __init__(self):
        super().__init__(supported_entity="CA_SIN", patterns=self.PATTERNS,
                         context=self.CONTEXT, supported_language="en")

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        digits = re.sub(r"\D", "", pattern_text)
        if digits[0] in "08":  # 0 and 8 are not issued to individuals
            return False
        return luhn_valid(digits)


class CaOhipRecognizer(PatternRecognizer):
    """Ontario health number: 10 digits (4-3-3), Luhn-valid, optional 2-letter version code."""

    PATTERNS = [Pattern("CA_OHIP",
                        r"(?<![\d-])\d{4}[ -]?\d{3}[ -]?\d{3}(?:[ -]?(?-i:[A-Z]{2}))?(?![\w-])", 0.4)]
    CONTEXT = ["health card", "health number", "ohip", "patient", "clinic", "hcn"]

    def __init__(self):
        super().__init__(supported_entity="CA_OHIP", patterns=self.PATTERNS,
                         context=self.CONTEXT, supported_language="en")

    def validate_result(self, pattern_text: str) -> Optional[bool]:
        return luhn_valid(re.sub(r"\D", "", pattern_text)[:10])


class CaPostalCodeRecognizer(PatternRecognizer):
    """Canadian postal code, e.g. N2L 3G1. Letters D F I O Q U are never used; W and Z never start a code."""

    PATTERNS = [Pattern("CA_POSTAL_CODE",
                        r"\b[ABCEGHJ-NPRSTVXY]\d[ABCEGHJ-NPRSTV-Z][ -]?\d[ABCEGHJ-NPRSTV-Z]\d\b", 0.6)]
    CONTEXT = ["postal", "code", "ship", "mail", "address", "on", "ontario"]

    def __init__(self):
        super().__init__(supported_entity="CA_POSTAL_CODE", patterns=self.PATTERNS,
                         context=self.CONTEXT, supported_language="en")


STREET_TYPES = (r"Street|St|Avenue|Ave|Road|Rd|Drive|Dr|Crescent|Cres|Court|Ct|Boulevard|Blvd|"
                r"Lane|Ln|Way|Place|Pl|Trail|Trl|Parkway|Pkwy|Terrace|Circle|Cir|Highway|Hwy")


class StreetAddressRecognizer(PatternRecognizer):
    """Street address: optional unit, civic number, 1-3 capitalised words, street type, optional direction."""

    PATTERNS = [Pattern(
        "STREET_ADDRESS",
        r"(?:\b(?:Unit|Apt|Suite)\s+\d+[A-Z]?,?\s+)?\b\d{1,5}\s+(?:(?-i:[A-Z])[\w'-]*\s+){1,3}"
        rf"(?:{STREET_TYPES})\b\.?(?:\s+(?:North|South|East|West|N|S|E|W)\b)?",
        0.6)]
    CONTEXT = ["address", "lives", "ship", "mail", "street"]

    def __init__(self):
        super().__init__(supported_entity="STREET_ADDRESS", patterns=self.PATTERNS,
                         context=self.CONTEXT, supported_language="en")


def canadian_recognizers():
    return [CaSinRecognizer(), CaOhipRecognizer(), CaPostalCodeRecognizer(), StreetAddressRecognizer()]
