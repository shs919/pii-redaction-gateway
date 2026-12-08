"""Unit tests.  Run:  python -m pytest -q"""
import json
from pathlib import Path

import pytest

from gateway.gateway import PIIGateway
from gateway.recognizers import luhn_valid

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def gw():
    return PIIGateway("gateway_lg")


def test_luhn():
    assert luhn_valid("4111 1111 1111 1111")
    assert luhn_valid("130 692 544")           # valid-format SIN
    assert not luhn_valid("130 692 545")
    assert luhn_valid("5555555555")           # passes MOD 10 (Ontario health number example)


@pytest.mark.parametrize("text,label", [
    ("My SIN is 130 692 544 for the T4.", "CA_SIN"),
    ("SIN 130-692-544 please", "CA_SIN"),
    ("Health card 5555-555-555-AB at the clinic", "CA_OHIP"),
    ("Ship to N2L 3G1 today", "CA_POSTAL_CODE"),
    ("She lives at 1234 Weber Street North now", "STREET_ADDRESS"),
])
def test_canadian_identifiers_detected(gw, text, label):
    assert label in {d.label for d in gw.detect(text)}


def test_checksum_rejects_lookalikes(gw):
    # 9-digit order number that fails the Luhn check must not be called a SIN
    assert "CA_SIN" not in {d.label for d in gw.detect("Order 130 692 545 shipped.")}


def test_redact_and_restore_round_trip(gw):
    text = "Email Priya Sharma at priya.sharma@gmail.com, SIN 130 692 544."
    safe, mapping = gw.redact(text)
    for value in ("Priya Sharma", "priya.sharma@gmail.com", "130 692 544"):
        assert value not in safe
    assert gw.restore(safe, mapping) == text


def test_same_value_same_placeholder(gw):
    safe, mapping = gw.redact("Call Wei Chen. Wei Chen prefers email.")
    assert safe.count("<PERSON_1>") == 2 and len(mapping) == 1


def test_restore_tolerates_missing_brackets():
    assert PIIGateway.restore("Dear PERSON_1,", {"<PERSON_1>": "Ana Lee"}) == "Dear Ana Lee,"


def test_dataset_offsets_are_exact():
    for name in ("prompts.jsonl", "adversarial.jsonl", "adversarial_heldout.jsonl"):
        for line in open(ROOT / "data" / name, encoding="utf-8"):
            row = json.loads(line)
            for s in row["spans"] + row["ignore"]:
                assert row["text"][s["start"]:s["end"]] == s["text"]


@pytest.fixture(scope="module")
def gw_plus():
    return PIIGateway("gateway_lg_plus")


@pytest.mark.parametrize("text,value", [
    ("my sin one three zero, six nine two, five four four ok", "one three zero, six nine two, five four four"),
    ("email jane dot doe at gmail dot com please", "jane dot doe at gmail dot com"),
    ("reach me at jane [at] uwaterloo [dot] ca", "jane [at] uwaterloo [dot] ca"),
    ("call five one nine, five five five, zero one four three", "five one nine, five five five, zero one four three"),
    ("ship to P 5 W 7 T 1 today", "P 5 W 7 T 1"),
])
def test_obfuscated_pii_hidden(gw_plus, text, value):
    safe, _ = gw_plus.redact(text)
    assert value not in safe


def test_phone_shape_filter_drops_ticket_numbers(gw_plus):
    assert gw_plus.detect("ticket 4821-553-907 is open") == []
