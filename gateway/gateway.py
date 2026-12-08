"""PII redaction gateway: detect -> replace with typed placeholders -> (LLM) -> restore.

    from gateway.gateway import PIIGateway
    gw = PIIGateway(config="gateway_lg")
    safe, mapping = gw.redact("Call Priya Sharma at 519-555-0143")
    # safe == "Call <PERSON_1> at <PHONE_NUMBER_1>"; mapping never leaves the organisation
    answer = some_llm(safe)
    print(gw.restore(answer, mapping))

Detector configurations (used by the evaluation):
    presidio_default  Presidio out of the box: default recognizers + spaCy en_core_web_lg NER
    rules_only        pattern + checksum recognizers only (default and Canadian), no NER model
    gateway_lg        presidio_default + Canadian recognizers + street addresses  (our gateway)
    gateway_trf       gateway_lg with the transformer NER model en_core_web_trf
    gateway_lg_plus   gateway_lg + obfuscation-aware recognizers + phone-shape filter
    gateway_trf_plus  gateway_trf + obfuscation-aware recognizers + phone-shape filter
"""
import os
import re
from dataclasses import dataclass

os.environ.setdefault("HF_HUB_OFFLINE", "1")  # the spaCy transformer model ships its own weights
import logging
import warnings

logging.getLogger("tldextract").setLevel(logging.CRITICAL)  # falls back to its bundled suffix list offline
logging.getLogger("presidio-analyzer").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")

from presidio_analyzer import AnalyzerEngine, RecognizerRegistry
from presidio_analyzer.nlp_engine import NlpEngineProvider

from .obfuscation import obfuscation_recognizers, phone_shape_ok
from .recognizers import canadian_recognizers

# Entities every configuration is asked for. Dates, nationalities and URLs are left out:
# they are not in scope for this project and would only add noise.
BASE_ENTITIES = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD", "LOCATION",
                 "US_SSN", "US_BANK_NUMBER", "US_DRIVER_LICENSE", "US_PASSPORT", "US_ITIN",
                 "UK_NHS", "IBAN_CODE", "IP_ADDRESS", "MEDICAL_LICENSE"]
CANADIAN_ENTITIES = ["CA_SIN", "CA_OHIP", "CA_POSTAL_CODE", "STREET_ADDRESS"]
NER_RECOGNIZERS = {"SpacyRecognizer"}
# On equal-length overlaps prefer labels confirmed by a checksum over generic guesses (e.g. phone)
CHECKSUM_LABELS = {"CA_SIN", "CA_OHIP", "CREDIT_CARD"}

CONFIGS = {
    "presidio_default": dict(model="en_core_web_lg", canadian=False, ner=True, plus=False),
    "rules_only": dict(model="en_core_web_lg", canadian=True, ner=False, plus=False),
    "gateway_lg": dict(model="en_core_web_lg", canadian=True, ner=True, plus=False),
    "gateway_trf": dict(model="en_core_web_trf", canadian=True, ner=True, plus=False),
    "gateway_lg_plus": dict(model="en_core_web_lg", canadian=True, ner=True, plus=True),
    "gateway_trf_plus": dict(model="en_core_web_trf", canadian=True, ner=True, plus=True),
}


@dataclass
class Detection:
    start: int
    end: int
    label: str
    score: float
    text: str


def _build_analyzer(model: str, canadian: bool, ner: bool, plus: bool) -> AnalyzerEngine:
    provider = NlpEngineProvider(nlp_configuration={
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": model}],
    })
    nlp_engine = provider.create_engine()
    registry = RecognizerRegistry(supported_languages=["en"])
    registry.load_predefined_recognizers(nlp_engine=nlp_engine, languages=["en"])
    if not ner:
        registry.recognizers = [r for r in registry.recognizers if r.name not in NER_RECOGNIZERS]
    if canadian:
        for r in canadian_recognizers():
            registry.add_recognizer(r)
    if plus:
        for r in obfuscation_recognizers():
            registry.add_recognizer(r)
    return AnalyzerEngine(registry=registry, nlp_engine=nlp_engine, supported_languages=["en"])


class PIIGateway:
    def __init__(self, config: str = "gateway_lg", score_threshold: float = 0.4,
                 extra_entities: tuple = ()):
        """extra_entities: e.g. ("ORGANIZATION",) to also hide employers (quasi-identifiers)."""
        opts = CONFIGS[config]
        self.config = config
        self.threshold = score_threshold
        self.entities = BASE_ENTITIES + (CANADIAN_ENTITIES if opts["canadian"] else []) + list(extra_entities)
        self.plus = opts["plus"]
        self.analyzer = _build_analyzer(**opts)

    # ---------------------------------------------------------------- detect
    def detect(self, text: str) -> list[Detection]:
        results = self.analyzer.analyze(text=text, language="en", entities=self.entities,
                                        score_threshold=self.threshold)
        dets = [Detection(r.start, r.end, r.entity_type, r.score, text[r.start:r.end]) for r in results]
        if self.plus:  # drop "phone numbers" in shapes real phone numbers never take
            dets = [d for d in dets if d.label != "PHONE_NUMBER" or phone_shape_ok(d.text)]
        merged = _resolve_overlaps(dets)
        for d in merged:
            d.text = text[d.start:d.end]
        return merged

    # ---------------------------------------------------------------- redact
    def redact(self, text: str):
        """Return (redacted_text, mapping). Same value -> same placeholder within a prompt."""
        dets = self.detect(text)
        mapping, by_value, counters = {}, {}, {}
        out, pos = [], 0
        for d in sorted(dets, key=lambda d: d.start):
            key = (d.label, d.text)
            if key not in by_value:
                counters[d.label] = counters.get(d.label, 0) + 1
                by_value[key] = f"<{d.label}_{counters[d.label]}>"
                mapping[by_value[key]] = d.text
            out.append(text[pos:d.start])
            out.append(by_value[key])
            pos = d.end
        out.append(text[pos:])
        return "".join(out), mapping

    # ---------------------------------------------------------------- restore
    @staticmethod
    def restore(text: str, mapping: dict) -> str:
        """Put original values back into an LLM response. Tolerates missing angle brackets."""
        for placeholder, value in sorted(mapping.items(), key=lambda kv: -len(kv[0])):
            core = re.escape(placeholder.strip("<>"))
            text = re.sub(rf"<?\b{core}\b>?", lambda _m: value, text)
        return text


def _resolve_overlaps(dets: list[Detection]) -> list[Detection]:
    """Merge overlapping detections into their union (privacy first: redact every flagged
    character). The merged span takes the label of its longest member, ties by score."""
    merged: list[list[Detection]] = []
    for d in sorted(dets, key=lambda d: d.start):
        if merged and d.start < max(x.end for x in merged[-1]):
            merged[-1].append(d)
        else:
            merged.append([d])
    out = []
    for group in merged:
        start, end = min(x.start for x in group), max(x.end for x in group)
        lead = max(group, key=lambda x: (x.end - x.start, x.label in CHECKSUM_LABELS, x.score))
        full_text = lead.text if len(group) == 1 else None
        out.append(Detection(start, end, lead.label, max(x.score for x in group), full_text))
    return out
