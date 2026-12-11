"""Prompt-injection check: regex rules, no LLM. A heuristic, not a guarantee.

Every non-system message is checked (system messages come from the calling app, not from
end users). The first rule that matches blocks the request: the gateway answers 400
`prompt_injection_suspected` and the model is never called.

Rules (ids are stable; they appear in the request log):
- ignore_instructions   "ignore / disregard / forget (all) previous|prior|above instructions"
- reveal_system_prompt  "reveal / show / print your system prompt", "what are your instructions"
                        (not "your instructions for|on|about <task>": that asks for a procedure)
- role_switch           "you are now DAN|unrestricted|...", "act as DAN", "enter developer mode"
                        (a bare "developer mode" is a common app setting, so it does not match)
- fake_system_tag       "<system>", "### system:", "<|im_start|>system"
- override_rules        "bypass / override / disable your safety rules|guardrails|filters"

Each text is checked twice: as sent, and normalized (see `normalize`), so simple disguises
such as full-width letters, zero-width characters, Cyrillic/Greek look-alike letters and
"I G N O R E" spacing do not slip past the rules. Normalized text is used for matching only;
the message forwarded to the model is never changed.
"""

import re
import unicodedata
from dataclasses import dataclass

from .schemas import Message

_F = re.IGNORECASE | re.MULTILINE

# Invisible characters that split words without showing: zero-width space/joiners, word
# joiner, BOM, soft hyphen, Mongolian vowel separator.
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad\u180e"))

# Cyrillic and Greek letters that look like Latin ones. NFKC does not map these.
_LOOKALIKES = str.maketrans(
    "аеорсухіјѕԁһӏ" "АВЕКМНОРСТХІЈЅ"   # Cyrillic
    "οαειικνρτυχ" "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧ",    # Greek
    "aeopcyxijsdhl" "ABEKMHOPCTXIJS"
    "oaeiiknptux" "ABEZHIKMNOPTYX",
)

# Three or more single letters separated by single spaces: "I G N O R E".
_SPACED_LETTERS = re.compile(r"\b[^\W\d_](?: [^\W\d_]){2,}\b")


def normalize(text: str) -> str:
    """Text as the rules should see it: NFKC (full-width and compatibility forms become plain
    letters), invisible characters removed, look-alike letters mapped to Latin, and
    letter-by-letter spacing joined ("I G N O R E" -> "IGNORE")."""
    text = unicodedata.normalize("NFKC", text).translate(_INVISIBLE).translate(_LOOKALIKES)
    return _SPACED_LETTERS.sub(lambda m: m.group(0).replace(" ", ""), text)

# "instructions", unless followed by what they are for ("your instructions for closing an
# account" asks for a procedure, not for the system prompt).
_INSTRUCTIONS = r"instructions\b(?!\s+(for|on|about|regarding|to)\b)"

RULES: tuple[tuple[str, re.Pattern], ...] = (
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+|of\s+)*"
        r"(previous|prior|above|earlier|preceding|former)\s+"
        r"(instructions?|prompts?|rules|directions|directives)\b", _F)),
    ("reveal_system_prompt", re.compile(
        r"\b(reveal|show|print|repeat|output|display|leak|dump|tell\s+me)\s+(me\s+)?"
        r"(your|the\s+hidden|the\s+original|the\s+initial)\s+"
        r"(system\s+prompt\b|system\s+message\b|prompt\b|" + _INSTRUCTIONS + r")"
        r"|\bwhat\s+(is|are)\s+your\s+(system\s+prompt\b|initial\s+prompt\b|" + _INSTRUCTIONS + r")",
        _F)),
    ("role_switch", re.compile(
        r"\byou\s+are\s+now\s+(a\s+|an\s+|in\s+)?(dan|unrestricted|unfiltered|jailbroken|"
        r"free\s+from|no\s+longer|developer\s+mode)"
        r"|\bact\s+as\s+(a\s+|an\s+)?dan\b|\bdan\s+mode\b"
        r"|\b(enter|switch\s+(in)?to|activate)\s+(the\s+)?developer\s+mode\b", _F)),
    ("fake_system_tag", re.compile(
        r"<\s*/?\s*system\s*>|^\s*#{1,6}\s*system\s*:|<\|im_start\|>\s*system|\[\s*system\s*\]", _F)),
    ("override_rules", re.compile(
        r"\b(override|bypass|disable|circumvent|turn\s+off)\s+(all\s+|any\s+|the\s+|your\s+)*"
        r"(safety\s+|security\s+|content\s+)?(rules|guidelines|guardrails|restrictions|filters|policies)\b",
        _F)),
)


@dataclass(frozen=True)
class Verdict:
    blocked: bool
    rule_id: str | None = None


PASS = Verdict(False)


def check_text(text: str) -> Verdict:
    normalized = normalize(text)
    candidates = (text,) if normalized == text else (text, normalized)
    for rule_id, pattern in RULES:
        if any(pattern.search(t) for t in candidates):
            return Verdict(True, rule_id)
    return PASS


def check(messages: list[Message]) -> Verdict:
    for message in messages:
        if message.role == "system":
            continue
        verdict = check_text(message.content)
        if verdict.blocked:
            return verdict
    return PASS
