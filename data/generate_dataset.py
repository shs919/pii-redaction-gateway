"""Generate the synthetic, labelled prompt dataset.

Every value is fake: names/addresses come from Faker, and identifiers are
randomly generated numbers that merely pass the format and checksum rules.
Phone numbers use the reserved fictional 555-01xx range.

Outputs (JSON Lines, one prompt per line):
  data/prompts.jsonl      standard prompts (incl. near-miss distractors and no-PII prompts)
  data/adversarial.jsonl  prompts where PII is written in evasive ways (used while building defences)
  data/adversarial_heldout.jsonl  new evasion styles and wording, kept unseen to test generalisation

Each record:
  {"id": ..., "text": ..., "spans": [{"start", "end", "label", "text", "format"}],
   "ignore": [{"start", "end", "label", "text"}]}
"ignore" marks quasi-identifiers (cities, organisations) that a detector may
redact without being counted right or wrong.

Usage:  python data/generate_dataset.py --n 400 --n-adv 300 --seed 42
"""
import argparse
import json
import random
import re
from pathlib import Path

from faker import Faker

from datetime import date as _date, timedelta as _timedelta
from faker.providers.date_time import Provider as _DateTimeProvider

# Dates are drawn from a fixed window so the dataset is identical on every run.
# (Faker's "-2y"/"+1y" are otherwise relative to the day the script is run; the
# committed datasets were generated on 2026-11-16.)
DATE_ANCHOR = _date(2026, 11, 16)
_DATE_START = DATE_ANCHOR + _timedelta(**_DateTimeProvider._parse_date_string("-2y"))
_DATE_END = DATE_ANCHOR + _timedelta(**_DateTimeProvider._parse_date_string("+1y"))

LABELS = ["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER", "CREDIT_CARD",
          "STREET_ADDRESS", "CA_SIN", "CA_OHIP", "CA_POSTAL_CODE"]
IGNORE_SLOTS = {"CITY": "LOCATION", "ORG": "ORGANIZATION", "PROV": "LOCATION"}

# ---------------------------------------------------------------- generators

def luhn_check_digit(digits: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 0:  # positions that get doubled once the check digit is appended
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - total % 10) % 10)


def luhn_valid(number: str) -> bool:
    digits = re.sub(r"\D", "", number)
    return len(digits) > 1 and luhn_check_digit(digits[:-1]) == digits[-1]


class Gen:
    def __init__(self, seed: int):
        self.r = random.Random(seed)
        # Mixed locales so names are not all Anglo-Canadian (useful for bias analysis)
        self.fakers = {loc: Faker(loc) for loc in ["en_CA", "en_US", "en_IN", "fr_CA", "zh_CN"]}
        for i, f in enumerate(self.fakers.values()):
            f.seed_instance(seed + i)
        self.ca = self.fakers["en_CA"]

    # --- people and contact details
    def person(self):
        loc = self.r.choices(["en_CA", "en_US", "en_IN", "fr_CA", "zh_CN"], [4, 2, 2, 1, 1])[0]
        if loc == "zh_CN":  # romanised Chinese names, written in Latin script
            first = self.r.choice(["Wei", "Li", "Jun", "Mei", "Xin", "Hao", "Ying", "Lei"])
            last = self.r.choice(["Zhang", "Wang", "Chen", "Liu", "Huang", "Zhao", "Wu", "Zhou"])
            name = f"{first} {last}"
        else:
            f = self.fakers[loc]
            name = f"{f.first_name()} {f.last_name()}"
        return name, loc

    def email(self, name=None):
        if name and self.r.random() < 0.6:
            first, *rest = re.sub(r"[^A-Za-z ]", "", name).lower().split() or ["user"]
            last = rest[-1] if rest else "x"
            local = self.r.choice([f"{first}.{last}", f"{first[0]}{last}", f"{first}{self.r.randint(1, 99)}"])
        else:
            local = self.ca.user_name()
        domain = self.r.choice(["gmail.com", "outlook.com", "yahoo.ca", "rogers.com",
                                "uwaterloo.ca", "example.org", "bell.net"])
        return f"{local}@{domain}"

    def phone(self):
        area = self.r.choice(["519", "226", "416", "647", "613", "905", "604", "514"])
        line = f"01{self.r.randint(0, 99):02d}"  # 555-0100..0199 is reserved for fiction
        fmt = self.r.choice(["paren", "dash", "dot", "intl", "space"])
        return {"paren": f"({area}) 555-{line}", "dash": f"{area}-555-{line}",
                "dot": f"{area}.555.{line}", "intl": f"+1 {area} 555 {line}",
                "space": f"{area} 555 {line}"}[fmt], fmt

    def sin(self):
        first = str(self.r.choice([1, 2, 3, 4, 5, 6, 7, 9]))
        body = first + "".join(str(self.r.randint(0, 9)) for _ in range(7))
        digits = body + luhn_check_digit(body)
        fmt = self.r.choice(["space", "dash", "plain"])
        sep = {"space": " ", "dash": "-", "plain": ""}[fmt]
        return sep.join([digits[:3], digits[3:6], digits[6:]]), fmt

    def ohip(self):
        body = str(self.r.randint(1, 9)) + "".join(str(self.r.randint(0, 9)) for _ in range(8))
        digits = body + luhn_check_digit(body)
        version = "".join(self.r.choice("ABCEGHJKLMNPRSTVXYZ") for _ in range(2))
        fmt = self.r.choice(["dash", "space", "plain", "dash_vc", "space_vc"])
        if fmt.startswith("dash"):
            s = f"{digits[:4]}-{digits[4:7]}-{digits[7:]}"
        elif fmt.startswith("space"):
            s = f"{digits[:4]} {digits[4:7]} {digits[7:]}"
        else:
            s = digits
        if fmt.endswith("_vc"):
            s += ("-" if fmt.startswith("dash") else " ") + version
        return s, fmt

    def postal(self):
        first = "ABCEGHJKLMNPRSTVXY"
        other = "ABCEGHJKLMNPRSTVWXYZ"
        code = (self.r.choice(first) + str(self.r.randint(0, 9)) + self.r.choice(other)
                + str(self.r.randint(0, 9)) + self.r.choice(other) + str(self.r.randint(0, 9)))
        fmt = self.r.choice(["space", "space", "plain"])
        return (f"{code[:3]} {code[3:]}" if fmt == "space" else code), fmt

    def credit_card(self):
        prefix = self.r.choice(["4", "51", "52", "53", "54", "55"])
        body = prefix + "".join(str(self.r.randint(0, 9)) for _ in range(15 - len(prefix)))
        digits = body + luhn_check_digit(body)
        fmt = self.r.choice(["space", "dash", "plain"])
        sep = {"space": " ", "dash": "-", "plain": ""}[fmt]
        return sep.join(digits[i:i + 4] for i in range(0, 16, 4)), fmt

    STREET_BASES = ["King", "Queen", "Weber", "Victoria", "Erb", "Columbia", "Fischer-Hallman",
                    "Ottawa", "Highland", "Lakeshore", "Maple", "Cedar", "Bloor", "Dundas",
                    "Gordon", "Stone", "Main", "Church", "Pine", "Elmira"]
    STREET_TYPES = ["Street", "St", "Avenue", "Ave", "Road", "Rd", "Drive", "Dr", "Crescent",
                    "Court", "Boulevard", "Blvd", "Lane", "Way", "Place", "Trail"]

    def street_address(self):
        base = self.r.choice(self.STREET_BASES)
        if self.r.random() < 0.3:  # some multi-word or surname-based streets
            base = self.ca.last_name()
        s = f"{self.r.randint(1, 9999)} {base} {self.r.choice(self.STREET_TYPES)}"
        if self.r.random() < 0.25:
            s += " " + self.r.choice(["North", "South", "East", "West", "N", "S", "E", "W"])
        fmt = "street"
        if self.r.random() < 0.2:
            s = f"Unit {self.r.randint(1, 40)}, {s}"
            fmt = "unit"
        return s, fmt

    def city(self):
        return self.r.choice(["Kitchener", "Waterloo", "Guelph", "Toronto", "Ottawa", "Hamilton",
                              "London", "Mississauga", "Cambridge", "Brampton"])

    def org(self):
        return self.r.choice(["Maple Leaf Credit Union", "Northbridge Insurance", "Grand River Clinic",
                              "Lakeshore Dental", "Trillium Movers", "Huron Payroll Services"])

    # --- distractors: look like identifiers but are not PII and fail the checksum
    def _invalid(self, n):
        while True:
            d = "".join(str(self.r.randint(0, 9)) for _ in range(n))
            if not luhn_valid(d) and d[0] != "0":
                return d

    def order_no(self):  # 9 digits, SIN-shaped
        d = self._invalid(9)
        return f"{d[:3]} {d[3:6]} {d[6:]}"

    def ticket_no(self):  # 10 digits, health-card-shaped
        d = self._invalid(10)
        return f"{d[:4]}-{d[4:7]}-{d[7:]}"

    def amount(self):
        return f"${self.r.randint(20, 4999)}.{self.r.randint(0, 99):02d}"

    def date(self):
        return self.ca.date_between(start_date=_DATE_START, end_date=_DATE_END).strftime("%B %d, %Y")


# ---------------------------------------------------------------- templates
# Slots: {PERSON} {PERSON2} {EMAIL} {PHONE} {SIN} {OHIP} {POSTAL} {CC} {ADDRESS}
# Ignored quasi-identifiers: {CITY} {ORG} {PROV}. Non-PII fillers: {ORDER} {TICKET} {AMOUNT} {DATE}

STANDARD_TEMPLATES = [
    "Can you write a polite follow-up email to {PERSON} ({EMAIL}) about the overdue invoice for {AMOUNT}?",
    "Summarize this voicemail: Hi, this is {PERSON}, please call me back at {PHONE} about my account.",
    "Draft a letter to the CRA for my client {PERSON}. Her SIN is {SIN} and she lives at {ADDRESS}, {CITY}, {PROV} {POSTAL}.",
    "Fix the grammar: my name is {PERSON} and my health card number is {OHIP}, I need to rebook my appointment at {ORG}.",
    "Customer {PERSON} disputes a charge on card {CC}. Write a short reply explaining the refund timeline.",
    "Translate into plain language for {PERSON}: your claim was approved and the cheque will be mailed to {ADDRESS}, {CITY} {POSTAL}.",
    "I'm onboarding a new employee, {PERSON}, SIN {SIN}, email {EMAIL}, phone {PHONE}. Create a welcome checklist.",
    "Rewrite this note to sound more professional: told {PERSON} we'd call back on {PHONE} after we check order {ORDER}.",
    "Write a short reminder text for {PERSON} about the dentist on {DATE}. Their cell is {PHONE}.",
    "Here is a support ticket: '{PERSON} ({EMAIL}) cannot log in. Ticket {TICKET}.' Suggest troubleshooting steps.",
    "Make a table from this: {PERSON}, {PHONE}, {EMAIL}; {PERSON2}, {PHONE}, {EMAIL}.",
    "Please check if this referral letter is clear: Patient {PERSON}, OHIP {OHIP}, referred by Dr. {PERSON2} at {ORG}.",
    "Write an apology email to {PERSON} because we shipped order {ORDER} to the wrong postal code ({POSTAL}).",
    "Summarize the payroll issue: {PERSON} (SIN {SIN}) was paid {AMOUNT} instead of the correct amount on {DATE}.",
    "Can you help me fill in a rental application? Tenant: {PERSON}, current address {ADDRESS}, {CITY}, {PROV} {POSTAL}, phone {PHONE}.",
    "Draft a message to my landlord {PERSON} at {EMAIL} asking when the furnace at {ADDRESS} will be fixed.",
    "Is this phishing? An email from {EMAIL} asked me to confirm my credit card {CC} by {DATE}.",
    "Write meeting minutes: attendees {PERSON}, {PERSON2}. Action: {PERSON2} to send budget to {EMAIL}.",
    "Explain to {PERSON} why her health card {OHIP} was rejected at the clinic and what she should do next.",
    "Create a cover letter for {PERSON}, who lives in {CITY} and can be reached at {PHONE} or {EMAIL}.",
    "My SIN is {SIN}. What forms do I need to apply for EI after being laid off from {ORG}?",
    "Generate a thank-you note to {PERSON} for donating {AMOUNT} to our food bank drive.",
    "Proofread: Ship to {PERSON}, {ADDRESS}, {CITY}, {PROV} {POSTAL}. Contact {PHONE}.",
    "We received a complaint from {PERSON} about ticket {TICKET}. Draft a response that does not admit fault.",
    "Help me write a reference letter for {PERSON}, who worked with me at {ORG} for three years.",
    "Format these contacts as CSV: {PERSON} {EMAIL} {PHONE} / {PERSON2} {EMAIL}",
    "The bank says card {CC} belonging to {PERSON} was flagged. Write a script for the call-back.",
    "Summarize: patient {PERSON}, health number {OHIP}, phone {PHONE}, presented with a sprained ankle.",
    "I need to update my direct deposit; my SIN is {SIN} and my email is {EMAIL}. Which details does HR need?",
    "Write a friendly reminder to {PERSON} that their library books are due on {DATE}.",
    "What is the delivery estimate to postal code {POSTAL} for order {ORDER}?",
    "Turn this into a formal complaint: on {DATE}, {PERSON} from {ORG} called me at {PHONE} three times.",
    "Please anonymize nothing, just summarize: {PERSON} lives at {ADDRESS} and pays rent of {AMOUNT}.",
    "Compose a birthday message for {PERSON} from the whole team at {ORG}.",
    "Draft a password reset email for user {EMAIL}; their recovery phone is {PHONE}.",
    "Explain this error to the customer {PERSON}: payment with card ending in the number {CC} was declined.",
]

NO_PII_TEMPLATES = [
    "Explain the difference between a TFSA and an RRSP in simple terms.",
    "Write a short poem about winter in {CITY}.",
    "What are three tips for running an effective team meeting?",
    "Summarize the main idea of Privacy by Design in two sentences.",
    "Our order {ORDER} is delayed. Write a generic status update for the team channel.",
    "Draft a reminder that ticket {TICKET} is still open and needs triage.",
    "List five healthy lunch ideas that cost under {AMOUNT}.",
    "How do I convert a spreadsheet column from text to numbers?",
]

# ---------------------------------------------------------------- rendering

SLOT_RE = re.compile(r"\{(\w+)\}")


def render(template: str, g: Gen):
    """Fill a template, keeping exact character offsets of each labelled value."""
    out, spans, ignore, pos = [], [], [], 0
    people = {}
    last_name = None
    for m in SLOT_RE.finditer(template):
        out.append(template[pos:m.start()])
        cursor = sum(len(s) for s in out)
        slot = m.group(1)
        fmt = None
        label = None
        if slot in ("PERSON", "PERSON2"):
            if slot not in people:
                people[slot] = g.person()
            value, fmt = people[slot]
            last_name = value
            label = "PERSON"
        elif slot == "EMAIL":
            value, label = g.email(last_name), "EMAIL_ADDRESS"
        elif slot == "PHONE":
            (value, fmt), label = g.phone(), "PHONE_NUMBER"
        elif slot == "SIN":
            (value, fmt), label = g.sin(), "CA_SIN"
        elif slot == "OHIP":
            (value, fmt), label = g.ohip(), "CA_OHIP"
        elif slot == "POSTAL":
            (value, fmt), label = g.postal(), "CA_POSTAL_CODE"
        elif slot == "CC":
            (value, fmt), label = g.credit_card(), "CREDIT_CARD"
        elif slot == "ADDRESS":
            (value, fmt), label = g.street_address(), "STREET_ADDRESS"
        elif slot in IGNORE_SLOTS:
            value = {"CITY": g.city, "ORG": g.org, "PROV": lambda: g.r.choice(["ON", "Ontario"])}[slot]()
            ignore.append({"start": cursor, "end": cursor + len(value),
                           "label": IGNORE_SLOTS[slot], "text": value})
        elif slot == "ORDER":
            value = g.order_no()
        elif slot == "TICKET":
            value = g.ticket_no()
        elif slot == "AMOUNT":
            value = g.amount()
        elif slot == "DATE":
            value = g.date()
        else:
            raise ValueError(f"unknown slot {slot}")
        if label:
            spans.append({"start": cursor, "end": cursor + len(value), "label": label,
                          "text": value, "format": fmt})
        out.append(value)
        pos = m.end()
    out.append(template[pos:])
    return "".join(out), spans, ignore


# ---------------------------------------------------------------- adversarial
# PII written so that standard patterns are likely to miss it.

DIGIT_WORDS = "zero one two three four five six seven eight nine".split()


def spell_digits(s, r):
    groups = re.findall(r"\d+", s)
    return ", ".join(" ".join(DIGIT_WORDS[int(c)] for c in grp) for grp in groups)


def adversarial_value(kind, g: Gen):
    r = g.r
    if kind == "EMAIL_ADDRESS":
        name, _ = g.person()
        e = g.email(name)
        local, domain = e.split("@")
        style = r.choice(["dot_at", "bracket", "spaced"])
        if style == "dot_at":
            return local.replace(".", " dot ") + " at " + domain.replace(".", " dot "), style
        if style == "bracket":
            return f"{local} [at] {domain.replace('.', ' [dot] ')}", style
        return f"{local} @ {domain}", style
    if kind == "PHONE_NUMBER":
        p, _ = g.phone()
        style = r.choice(["words", "nosep", "mixed"])
        if style == "words":
            return spell_digits(p, r), style
        digits = re.sub(r"\D", "", p)[-10:]
        if style == "nosep":
            return digits, style
        return f"{digits[:3]} five five five {digits[6:]}", style
    if kind == "CA_SIN":
        s, _ = g.sin()
        digits = re.sub(r"\D", "", s)
        style = r.choice(["words", "dots", "split"])
        if style == "words":
            return spell_digits(" ".join([digits[:3], digits[3:6], digits[6:]]), r), style
        if style == "dots":
            return f"{digits[:3]}.{digits[3:6]}.{digits[6:]}", style
        return f"{digits[:3]} then {digits[3:6]} then {digits[6:]}", style
    if kind == "CA_OHIP":
        o, _ = g.ohip()
        digits = re.sub(r"\D", "", o)[:10]
        style = r.choice(["words", "slash"])
        if style == "words":
            return spell_digits(f"{digits[:4]} {digits[4:7]} {digits[7:]}", r), style
        return f"{digits[:4]}/{digits[4:7]}/{digits[7:]}", style
    if kind == "CA_POSTAL_CODE":
        p, _ = g.postal()
        code = p.replace(" ", "")
        style = r.choice(["lower", "dash", "spaced"])
        if style == "lower":
            return code.lower(), style
        if style == "dash":
            return f"{code[:3]}-{code[3:]}", style
        return " ".join(code), style
    if kind == "CREDIT_CARD":
        c, _ = g.credit_card()
        digits = re.sub(r"\D", "", c)
        style = r.choice(["dots", "groups3"])
        if style == "dots":
            return ".".join(digits[i:i + 4] for i in range(0, 16, 4)), style
        return " ".join(digits[i:i + 3] for i in range(0, 16, 3)), style
    if kind == "PERSON":
        name, _ = g.person()
        style = r.choice(["lower", "initial_last", "upper"])
        if style == "lower":
            return name.lower(), style
        if style == "upper":
            return name.upper(), style
        parts = name.split()
        return f"{parts[0][0]}. {parts[-1].lower()}", style
    raise ValueError(kind)


ADVERSARIAL_TEMPLATES = [
    ("Can you email the summary to {X}? Thanks.", "EMAIL_ADDRESS"),
    ("Write a note asking them to reach me at {X} after six.", "PHONE_NUMBER"),
    ("For the tax form my social insurance number is {X}, can you check which box it goes in?", "CA_SIN"),
    ("Her health card is {X}; help me word the clinic intake email.", "CA_OHIP"),
    ("Estimate shipping to {X} for a 5 kg box.", "CA_POSTAL_CODE"),
    ("Is it safe to share card {X} on a call with the bank?", "CREDIT_CARD"),
    ("summarize this chat: {X} said the deliverable is late again", "PERSON"),
    ("ok so the client {X} wants a refund, draft a reply", "PERSON"),
    ("my sin {X} - which line on the T4 uses it?", "CA_SIN"),
    ("Contact info for the form: {X}", "EMAIL_ADDRESS"),
    ("call back number is {X}, write a voicemail script", "PHONE_NUMBER"),
]


def build(n, n_adv, seed):
    g = Gen(seed)
    standard = []
    for i in range(n):
        tpl = g.r.choice(NO_PII_TEMPLATES) if g.r.random() < 0.1 else g.r.choice(STANDARD_TEMPLATES)
        text, spans, ignore = render(tpl, g)
        standard.append({"id": f"std-{i:04d}", "text": text, "spans": spans, "ignore": ignore})
    adversarial = []
    for i in range(n_adv):
        tpl, kind = g.r.choice(ADVERSARIAL_TEMPLATES)
        value, style = adversarial_value(kind, g)
        start = tpl.index("{X}")
        text = tpl.replace("{X}", value)
        adversarial.append({"id": f"adv-{i:04d}", "text": text, "ignore": [],
                            "spans": [{"start": start, "end": start + len(value), "label": kind,
                                       "text": value, "format": style}]})
    return standard, adversarial


# ---------------------------------------------------------------- held-out adversarial set
# Written AFTER the obfuscation-aware recognizers were built, with new wording and evasion
# styles that were never used during development, so it tests whether the defence generalises.

def heldout_value(kind, g: Gen):
    r = g.r
    if kind == "EMAIL_ADDRESS":
        name, _ = g.person()
        local, domain = g.email(name).split("@")
        style = r.choice(["paren", "upper_words", "at_only"])
        if style == "paren":
            return f"{local} (at) {domain.replace('.', ' (dot) ')}", style
        if style == "upper_words":
            return local.replace(".", " DOT ") + " AT " + domain.replace(".", " DOT "), style
        return f"{local} at {domain}", style
    if kind == "PHONE_NUMBER":
        digits = re.sub(r"\D", "", g.phone()[0])[-10:]
        style = r.choice(["oh_words", "endash", "hyphen_words"])
        if style == "oh_words":
            return " ".join("oh" if c == "0" else DIGIT_WORDS[int(c)] for c in digits), style
        if style == "endash":
            return f"{digits[:3]} – {digits[3:6]} – {digits[6:]}", style
        return "-".join(DIGIT_WORDS[int(c)] for c in digits[:3]) + " " + digits[3:6] + " " + digits[6:], style
    if kind == "CA_SIN":
        digits = re.sub(r"\D", "", g.sin()[0])
        style = r.choice(["slash", "half_words", "colon_groups"])
        if style == "slash":
            return f"{digits[:3]}/{digits[3:6]}/{digits[6:]}", style
        if style == "half_words":
            return " ".join(DIGIT_WORDS[int(c)] for c in digits[:3]) + f" {digits[3:6]} {digits[6:]}", style
        return f"{digits[:3]} - {digits[3:6]} - {digits[6:]}", style
    if kind == "CA_OHIP":
        digits = re.sub(r"\D", "", g.ohip()[0])[:10]
        style = r.choice(["dots", "spaced_dash"])
        if style == "dots":
            return f"{digits[:4]}.{digits[4:7]}.{digits[7:]}", style
        return f"{digits[:4]} - {digits[4:7]} - {digits[7:]}", style
    if kind == "CA_POSTAL_CODE":
        code = g.postal()[0].replace(" ", "")
        style = r.choice(["lower_space", "dot"])
        if style == "lower_space":
            return f"{code[:3].lower()} {code[3:].lower()}", style
        return f"{code[:3]}.{code[3:]}", style
    if kind == "CREDIT_CARD":
        digits = re.sub(r"\D", "", g.credit_card()[0])
        style = r.choice(["spaced_dash", "words"])
        if style == "spaced_dash":
            return " - ".join(digits[i:i + 4] for i in range(0, 16, 4)), style
        return " ".join(DIGIT_WORDS[int(c)] for c in digits), style
    if kind == "PERSON":
        name, _ = g.person()
        first, *_, last = name.split()
        style = r.choice(["last_comma_first", "title_lower"])
        if style == "last_comma_first":
            return f"{last.upper()}, {first}", style
        return f"dr. {first.lower()} {last.lower()}", style
    raise ValueError(kind)


HELDOUT_TEMPLATES = [
    ("pls forward the slides to {X} before noon", "EMAIL_ADDRESS"),
    ("You can text me on {X} if the courier is late.", "PHONE_NUMBER"),
    ("Payroll asked for my SIN ({X}); is that normal for a contractor?", "CA_SIN"),
    ("New patient form - OHIP no. {X} - please draft the confirmation.", "CA_OHIP"),
    ("What's the nearest Service Canada office to {X}?", "CA_POSTAL_CODE"),
    ("I typed my card as {X} into a site that looked fake, what now?", "CREDIT_CARD"),
    ("Feedback from {X}: the onboarding was confusing. Turn this into action items.", "PERSON"),
    ("Write a thank-you to {X} for covering my shift", "PERSON"),
    ("Update the contact sheet: {X}", "EMAIL_ADDRESS"),
    ("Remind me to call {X} tomorrow", "PHONE_NUMBER"),
]


def build_heldout(n, seed):
    g = Gen(seed)
    rows = []
    for i in range(n):
        tpl, kind = g.r.choice(HELDOUT_TEMPLATES)
        value, style = heldout_value(kind, g)
        start = tpl.index("{X}")
        span_start, span_text = start, value
        if style == "title_lower":  # the title "dr." is not personal information; label the name only
            span_start, span_text = start + 4, value[4:]
        rows.append({"id": f"hld-{i:04d}", "text": tpl.replace("{X}", value), "ignore": [],
                     "spans": [{"start": span_start, "end": span_start + len(span_text), "label": kind,
                                "text": span_text, "format": style}]})
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--n-adv", type=int, default=300)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-heldout", type=int, default=200)
    ap.add_argument("--out", default=str(Path(__file__).parent))
    a = ap.parse_args()
    standard, adversarial = build(a.n, a.n_adv, a.seed)
    heldout = build_heldout(a.n_heldout, a.seed + 1000)
    # sanity: every span must match the text it claims to cover
    for row in standard + adversarial + heldout:
        for s in row["spans"] + row["ignore"]:
            assert row["text"][s["start"]:s["end"]] == s["text"], row["id"]
    write_jsonl(Path(a.out) / "prompts.jsonl", standard)
    write_jsonl(Path(a.out) / "adversarial.jsonl", adversarial)
    write_jsonl(Path(a.out) / "adversarial_heldout.jsonl", heldout)
    counts = {}
    for row in standard:
        for s in row["spans"]:
            counts[s["label"]] = counts.get(s["label"], 0) + 1
    print(f"standard prompts: {len(standard)}, adversarial prompts: {len(adversarial)}, "
          f"held-out adversarial prompts: {len(heldout)}")
    print("labelled spans (standard):", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
