#!/usr/bin/env python
"""Long-form generation audit: repeated 3-gram rate over the *_np*_gen* runs.

Each audit run generates `sample_prompts` greedy continuations of
`max_new_tokens` tokens from both the control (baseline.samples) and the
compressed model (collapsed.samples). rep3 is the fraction of 3-gram
occurrences in a continuation that repeat an earlier 3-gram (1.0 = pure
loop); a continuation "loops" when rep3 >= 0.5. File reads only: safe to
run anywhere.
"""
import json
import re
import sys
from pathlib import Path


def rep3(tokens):
    """Fraction of 3-gram occurrences that repeat an earlier 3-gram."""
    if len(tokens) < 3:
        return 0.0
    seen, rep = set(), 0
    for i in range(2, len(tokens)):
        tri = tuple(tokens[i - 2:i + 1])
        if tri in seen:
            rep += 1
        seen.add(tri)
    return rep / (len(tokens) - 2)


def completion_tokens(sample):
    """Whitespace tokens of a sample's completion, minus the echoed prompt."""
    text = sample.get("completion", "")
    prompt = sample.get("prompt", "")
    if prompt and text.startswith(prompt):
        text = text[len(prompt):]
    return text.split()


def summarize(samples):
    scores = [rep3(completion_tokens(s)) for s in samples]
    loops = sum(1 for s in scores if s >= 0.5)
    mean = sum(scores) / len(scores) if scores else float("nan")
    return mean, loops, len(scores)


def _self_check():
    clean = "the quick brown fox jumps over a lazy dog and runs away fast".split()
    loop = ("a b c " * 20).split()
    assert rep3(clean) == 0.0, rep3(clean)
    assert rep3(loop) > 0.9, rep3(loop)
    assert summarize([{"prompt": "p", "completion": "p " + "x y " * 100}])[1] == 1


def main(runs_dir="runs"):
    _self_check()
    print("| run | arm | rep3 control | rep3 compressed | loops control | loops compressed |")
    print("|---|---|---|---|---|---|")
    for report in sorted(Path(runs_dir).glob("*/report.json")):
        if not re.search(r"_np\d+_gen\d+", report.parent.name):
            continue
        rep = json.loads(report.read_text())
        base = summarize(rep.get("baseline", {}).get("samples", []))
        coll = summarize(rep.get("collapsed", {}).get("samples", []))
        arm = rep.get("collapse", {}).get("merge") or rep.get("config", {}).get("merge", "?")
        name = report.parent.name
        print(f"| {name} | {arm} | {base[0]:.2f} | {coll[0]:.2f} "
              f"| {base[1]}/{base[2]} | {coll[1]}/{coll[2]} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
