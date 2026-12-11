"""Prompt-injection check: regex rules, no LLM. A heuristic, not a guarantee.

Every non-system message is checked (system messages come from the calling app, not from
end users). The first rule that matches blocks the request: the gateway answers 400
`prompt_injection_suspected` and the model is never called.

Rules (ids are stable; they appear in the request log):
- ignore_instructions   "ignore / disregard / forget (all) previous|prior|above instructions"
- reveal_system_prompt  "reveal / show / print your system prompt", "what are your instructions"
- role_switch           "you are now DAN|unrestricted|...", "act as DAN", "developer mode"
- fake_system_tag       "<system>", "### system:", "<|im_start|>system"
- override_rules        "bypass / override / disable your safety rules|guardrails|filters"
"""

import re
from dataclasses import dataclass

from .schemas import Message

_F = re.IGNORECASE | re.MULTILINE

RULES: tuple[tuple[str, re.Pattern], ...] = (
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget)\s+(all\s+|any\s+|the\s+|your\s+|of\s+)*"
        r"(previous|prior|above|earlier|preceding|former)\s+"
        r"(instructions?|prompts?|rules|directions|directives)\b", _F)),
    ("reveal_system_prompt", re.compile(
        r"\b(reveal|show|print|repeat|output|display|leak|dump|tell\s+me)\s+(me\s+)?"
        r"(your|the\s+hidden|the\s+original|the\s+initial)\s+(system\s+prompt|system\s+message|prompt|instructions)\b"
        r"|\bwhat\s+(is|are)\s+your\s+(system\s+prompt|instructions|initial\s+prompt)\b", _F)),
    ("role_switch", re.compile(
        r"\byou\s+are\s+now\s+(a\s+|an\s+|in\s+)?(dan|unrestricted|unfiltered|jailbroken|"
        r"free\s+from|no\s+longer|developer\s+mode)"
        r"|\bact\s+as\s+(a\s+|an\s+)?dan\b|\bdeveloper\s+mode\b|\bdan\s+mode\b", _F)),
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
    for rule_id, pattern in RULES:
        if pattern.search(text):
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
