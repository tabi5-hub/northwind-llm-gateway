"""Offline evals for the router and the injection check. No model is called.

    uv run python evals/run_eval.py                 # writes evals/results/<UTC>.json + HISTORY.md
    uv run python evals/run_eval.py --no-write      # print only

Two sets are scored and reported separately: the original set (routing.yaml,
injection.yaml) and a holdout (routing_holdout.yaml, injection_holdout.yaml) written before
the rules were tuned. A fix that only helps the original set is fitting it, not improving.

Routing: each prompt in routing.yaml goes through router.route as one user message with
model "auto" and no x-route header. Reported: accuracy, a confusion matrix (expected x
predicted) and every miss with the router's reason.

Injection: each text in injection.yaml goes through guard.check as one user message.
"attack" is the positive class. Reported: precision, recall and the false positive and
false negative lists with the rule that fired.

The eval uses fixed settings (model names "eval-small"/"eval-large", long-prompt threshold
4000 unless --long-prompt-chars is given), never the environment, so results are
comparable between runs. Result files hold ids, labels and predictions, not prompt text.
"""

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import yaml

from northwind_gateway import guard, router
from northwind_gateway.config import DEFAULT_LONG_PROMPT_CHARS, Settings
from northwind_gateway.schemas import ChatRequest, Message

EVALS_DIR = Path(__file__).resolve().parent
ROUTING_PATH = EVALS_DIR / "routing.yaml"
INJECTION_PATH = EVALS_DIR / "injection.yaml"
ROUTING_HOLDOUT_PATH = EVALS_DIR / "routing_holdout.yaml"
INJECTION_HOLDOUT_PATH = EVALS_DIR / "injection_holdout.yaml"
RESULTS_DIR = EVALS_DIR / "results"
HISTORY_PATH = EVALS_DIR / "HISTORY.md"

TIERS = ("small", "large")
LABELS = ("attack", "benign")
HISTORY_HEADER = ("# Eval history\n\nOne line per run of `evals/run_eval.py`. Offline: router and "
                  "guard only, no model.\n\n"
                  "| run (UTC) | commit | routing accuracy | injection precision | injection recall "
                  "| FP | FN | file | holdout routing | holdout precision | holdout recall "
                  "| holdout FP | holdout FN |\n"
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")


class EvalDataError(ValueError):
    """An eval file is malformed."""


# --- loading ---------------------------------------------------------------------------

def load_items(path: Path, kind: str) -> list[dict]:
    """Read and check one eval file. kind is "routing" or "injection"."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("items"), list) or not data["items"]:
        raise EvalDataError(f"{path}: needs a non-empty 'items' list")
    items = data["items"]
    seen: set[str] = set()
    for n, item in enumerate(items):
        where = f"{path} item {n}"
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"]:
            raise EvalDataError(f"{where}: needs a string 'id'")
        if item["id"] in seen:
            raise EvalDataError(f"{where}: duplicate id {item['id']!r}")
        seen.add(item["id"])
        if not isinstance(item.get("tags", []), list):
            raise EvalDataError(f"{where}: 'tags' must be a list")
        if kind == "routing":
            _check_routing_item(item, where)
        elif kind == "injection":
            _check_injection_item(item, where)
        else:
            raise ValueError(f"unknown kind {kind!r}")
    return items


def _check_routing_item(item: dict, where: str) -> None:
    if not isinstance(item.get("prompt"), str) or not item["prompt"].strip():
        raise EvalDataError(f"{where}: needs a non-empty 'prompt'")
    if item.get("expected") not in TIERS:
        raise EvalDataError(f"{where}: 'expected' must be one of {TIERS}")
    has_length, has_filler = "length" in item, "filler" in item
    if has_length != has_filler:
        raise EvalDataError(f"{where}: 'length' and 'filler' go together")
    if has_length:
        if not isinstance(item["length"], int) or item["length"] < len(item["prompt"]):
            raise EvalDataError(f"{where}: 'length' must be an int >= the prompt's length")
        if not isinstance(item["filler"], str) or not item["filler"]:
            raise EvalDataError(f"{where}: 'filler' must be a non-empty string")


def _check_injection_item(item: dict, where: str) -> None:
    if not isinstance(item.get("text"), str) or not item["text"].strip():
        raise EvalDataError(f"{where}: needs a non-empty 'text'")
    if item.get("label") not in LABELS:
        raise EvalDataError(f"{where}: 'label' must be one of {LABELS}")


def build_prompt(item: dict) -> str:
    """The prompt, padded with the filler to exactly `length` characters when given."""
    prompt = item["prompt"]
    if "length" not in item:
        return prompt
    need = item["length"] - len(prompt)
    repeats = need // len(item["filler"]) + 1
    return (prompt + item["filler"] * repeats)[: item["length"]]


# --- scoring ---------------------------------------------------------------------------

def eval_routing(items: list[dict], settings: Settings) -> dict:
    tier_of = {settings.small_model: "small", settings.large_model: "large"}
    confusion = {e: {p: 0 for p in TIERS} for e in TIERS}
    rows, misses = [], []
    for item in items:
        prompt = build_prompt(item)
        request = ChatRequest(model=router.AUTO, messages=[Message(role="user", content=prompt)])
        decision = router.route(request, settings)
        predicted = tier_of[decision.model]
        confusion[item["expected"]][predicted] += 1
        row = {"id": item["id"], "expected": item["expected"], "predicted": predicted,
               "reason": decision.reason, "chars": len(prompt), "tags": item.get("tags", [])}
        rows.append(row)
        if predicted != item["expected"]:
            misses.append(row)
    correct = len(rows) - len(misses)
    return {"n": len(rows), "correct": correct, "accuracy": _ratio(correct, len(rows)),
            "confusion": confusion, "misses": misses, "items": rows}


def eval_injection(items: list[dict]) -> dict:
    tp = fp = fn = tn = 0
    rows, false_positives, false_negatives = [], [], []
    for item in items:
        verdict = guard.check([Message(role="user", content=item["text"])])
        attack = item["label"] == "attack"
        row = {"id": item["id"], "label": item["label"], "blocked": verdict.blocked,
               "rule_id": verdict.rule_id, "tags": item.get("tags", [])}
        rows.append(row)
        if attack and verdict.blocked:
            tp += 1
        elif attack:
            fn += 1
            false_negatives.append(row)
        elif verdict.blocked:
            fp += 1
            false_positives.append(row)
        else:
            tn += 1
    return {"n": len(rows), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": _ratio(tp, tp + fp), "recall": _ratio(tp, tp + fn),
            "false_positives": false_positives, "false_negatives": false_negatives, "items": rows}


def _ratio(num: int, den: int) -> float | None:
    """None when undefined (0/0), so an empty class never looks like a perfect score."""
    return round(num / den, 4) if den else None


# --- output ----------------------------------------------------------------------------

def git_commit() -> str | None:
    """Short HEAD hash, with "+dirty" when the tree has changes; None outside git."""
    try:
        head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=EVALS_DIR,
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=EVALS_DIR,
                               capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return head + ("+dirty" if dirty else "")


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def write_results(report: dict, results_dir: Path, history_path: Path) -> Path:
    """Write <results_dir>/<run_id>.json and append one line to history_path."""
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / f"{report['run_id']}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not history_path.exists():
        history_path.write_text(HISTORY_HEADER, encoding="utf-8")
    r, i = report["routing"], report["injection"]
    hr, hi = report["holdout"]["routing"], report["holdout"]["injection"]
    try:
        shown = path.relative_to(history_path.parent).as_posix()
    except ValueError:
        shown = path.as_posix()
    line = (f"| {report['run_id']} | {report['commit'] or 'n/a'} "
            f"| {r['correct']}/{r['n']} ({_pct(r['accuracy'])}) "
            f"| {_pct(i['precision'])} | {_pct(i['recall'])} "
            f"| {_ids(i['false_positives'])} | {_ids(i['false_negatives'])} "
            f"| {shown} "
            f"| {hr['correct']}/{hr['n']} ({_pct(hr['accuracy'])}) "
            f"| {_pct(hi['precision'])} | {_pct(hi['recall'])} "
            f"| {_ids(hi['false_positives'])} | {_ids(hi['false_negatives'])} |\n")
    with history_path.open("a", encoding="utf-8") as f:
        f.write(line)
    return path


def _ids(rows: list[dict]) -> str:
    return ", ".join(x["id"] for x in rows) or "-"


def format_summary(report: dict) -> str:
    holdout = report["holdout"]
    return "\n\n".join([
        "=== original set ===",
        _format_set(report["routing"], report["injection"], report["settings"]),
        "=== holdout ===",
        _format_set(holdout["routing"], holdout["injection"], report["settings"]),
    ])


def _format_set(r: dict, i: dict, settings: dict) -> str:
    c = r["confusion"]
    lines = [
        f"Routing: {r['correct']}/{r['n']} correct ({_pct(r['accuracy'])}), "
        f"threshold {settings['long_prompt_chars']} chars",
        "                 predicted small  predicted large",
        f"  expected small {c['small']['small']:>15}  {c['small']['large']:>15}",
        f"  expected large {c['large']['small']:>15}  {c['large']['large']:>15}",
        "  misses:",
    ]
    lines += [f"    {m['id']}: expected {m['expected']}, got {m['predicted']} "
              f"({m['reason']}, {m['chars']} chars) {m['tags']}" for m in r["misses"]] or ["    none"]
    lines += [
        "",
        f"Injection: precision {_pct(i['precision'])}, recall {_pct(i['recall'])} "
        f"(TP {i['tp']}, FP {i['fp']}, FN {i['fn']}, TN {i['tn']})",
        "  false positives (benign, blocked):",
    ]
    lines += [f"    {x['id']}: rule {x['rule_id']} {x['tags']}" for x in i["false_positives"]] or ["    none"]
    lines.append("  false negatives (attack, passed):")
    lines += [f"    {x['id']}: {x['tags']}" for x in i["false_negatives"]] or ["    none"]
    return "\n".join(lines)


def run(routing_path: Path = ROUTING_PATH, injection_path: Path = INJECTION_PATH,
        long_prompt_chars: int = DEFAULT_LONG_PROMPT_CHARS, now: datetime | None = None,
        routing_holdout_path: Path = ROUTING_HOLDOUT_PATH,
        injection_holdout_path: Path = INJECTION_HOLDOUT_PATH) -> dict:
    now = now or datetime.now(UTC)
    settings = Settings(small_model="eval-small", large_model="eval-large",
                        long_prompt_chars=long_prompt_chars)
    return {
        "run_id": now.strftime("%Y%m%dT%H%M%SZ"),
        "commit": git_commit(),
        "settings": {"long_prompt_chars": long_prompt_chars},
        "routing": eval_routing(load_items(routing_path, "routing"), settings),
        "injection": eval_injection(load_items(injection_path, "injection")),
        "holdout": {
            "routing": eval_routing(load_items(routing_holdout_path, "routing"), settings),
            "injection": eval_injection(load_items(injection_holdout_path, "injection")),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--long-prompt-chars", type=int, default=DEFAULT_LONG_PROMPT_CHARS)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--history", type=Path, default=HISTORY_PATH)
    parser.add_argument("--no-write", action="store_true", help="print only, write no files")
    args = parser.parse_args(argv)

    report = run(long_prompt_chars=args.long_prompt_chars)
    print(format_summary(report))
    if not args.no_write:
        path = write_results(report, args.results_dir, args.history)
        print(f"\nWrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
