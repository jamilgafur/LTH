#!/usr/bin/env python
"""Long-form generation audit over the *_np*_gen* runs.

Each audit run generates `sample_prompts` continuations of `max_new_tokens`
tokens from both the control (baseline) and the compressed model (collapsed),
in two decodes: greedy (`samples`) and temperature/top-p (`samples_sampled`;
old runs only have greedy). rep3 is the fraction of 3-gram occurrences in a
continuation that repeat an earlier 3-gram (1.0 = pure loop); a continuation
"loops" when rep3 >= 0.5. distinct2 (distinct bigrams / bigrams) catches
short-range repetition that 3-grams miss. File reads only: safe to run
anywhere.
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


def distinct2(tokens):
    """Distinct bigrams / bigrams (1.0 = no bigram ever repeats)."""
    if len(tokens) < 2:
        return 1.0
    bigrams = [tuple(tokens[i - 1:i + 1]) for i in range(1, len(tokens))]
    return len(set(bigrams)) / len(bigrams)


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
    d2 = (sum(distinct2(completion_tokens(s)) for s in samples) / len(samples)
          if samples else float("nan"))
    return mean, loops, len(scores), d2


# --- quality metrics: what rep3/distinct2 cannot see (near-duplicate
# sentences, markup spam, language detours, drifting off the article) ---

_SENT = re.compile(r"(?<=[.!?])\s+")
_STOP = {
    "en": set("the a an and of to in is was for it on with as at by be this "
              "that from or not are were has have had their its his her".split()),
    "de": set("der die und das ist ein eine nicht mit sich auch für den dem "
              "des im auf es sie er ich als bei nach über".split()),
    "fr": set("le la et les des une un est dans pour qui que ne pas au avec "
              "sur ce il elle ou sont dans tout plus ses".split()),
    "es": set("el la de los las que y en un una es por con no para se del al "
              "lo como más sus pero este esa".split()),
}


def sent_dup(text):
    """Fraction of sentences that near-duplicate an earlier sentence (token
    overlap coefficient >= 0.7). Catches the 'success in Europe ... said
    twice' smoothing that 3-gram repetition misses."""
    sents = [s.lower().split() for s in _SENT.split(text) if len(s.split()) >= 4]
    dup = 0
    for i, s in enumerate(sents):
        for t in sents[:i]:
            inter = len(set(s) & set(t))
            if inter / min(len(s), len(t)) >= 0.7:
                dup += 1
                break
    return dup / len(sents) if sents else 0.0


def spam_ratio(tokens):
    """Fraction of tokens that are punctuation/markup noise (wikicode dumps
    like `|||| [[#1021265|]]`). Normal prose sits near 0.2 (wiki tokenization
    separates punctuation); pure numbers stay clean."""
    if not tokens:
        return 0.0
    bad = sum(1 for t in tokens
              if not re.search(r"[A-Za-z]", t)
              and not re.fullmatch(r"\d+([.,:]\d+)*%?", t))
    return bad / len(tokens)


def lang_of(text):
    """Majority language of `text` by stopword counts (en/de/fr/es), else None."""
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    scores = {k: sum(w in v for w in words) for k, v in _STOP.items()}
    best = max(scores, key=scores.get)
    return best if words and scores[best] else None


def lang_consistency(prompt, completion):
    """1.0 when the continuation keeps the prompt's language (the audit saw
    German/French detours from English prompts)."""
    lp = lang_of(prompt)
    return 1.0 if lp is None else float(lang_of(completion) == lp)


def rouge_l(tokens, ref_tokens):
    """ROUGE-L F: harmonic mean of LCS precision/recall over token sequences."""
    if not tokens or not ref_tokens:
        return 0.0
    prev = [0] * (len(ref_tokens) + 1)
    for t in tokens:
        cur = [0]
        for j, r in enumerate(ref_tokens, 1):
            cur.append(prev[j - 1] + 1 if t == r else max(prev[j], cur[j - 1]))
        prev = cur
    return 2 * prev[-1] / (len(tokens) + len(ref_tokens))


def content_overlap(text, ref):
    """Fraction of the reference's content words (alpha >= 4, not English stop
    words) that appear in the completion: did it stay on the article?"""
    ref_c = {w for w in re.findall(r"[a-z]{4,}", ref.lower()) if w not in _STOP["en"]}
    if not ref_c:
        return 0.0
    have = set(re.findall(r"[a-z]{4,}", text.lower()))
    return len(ref_c & have) / len(ref_c)


def quality_summarize(samples, ref_by_prompt=None):
    """Means of (sent_dup, spam, lang-consistency, rouge-L, content-overlap)
    over samples; reference metrics are None without a paired continuation."""
    if not samples:
        return (float("nan"),) * 5
    rows = []
    for s in samples:
        text = s.get("completion", "")
        prompt = s.get("prompt", "")
        body = text[len(prompt):] if prompt and text.startswith(prompt) else text
        ref = (ref_by_prompt or {}).get(prompt)
        rows.append((sent_dup(body), spam_ratio(completion_tokens(s)),
                     lang_consistency(prompt, body),
                     rouge_l(completion_tokens(s), ref.split()) if ref else None,
                     content_overlap(body, ref) if ref else None))
    out = []
    for i in range(5):
        col = [r[i] for r in rows if r[i] is not None]
        out.append(sum(col) / len(col) if col else None)
    return tuple(out)


def _references(cfg, cache):
    """prompt -> reference-continuation map rebuilt from the run's corpus
    (prompt construction is deterministic). {} when the corpus is unavailable."""
    key = (cfg.get("corpus", "wikitext2"), cfg.get("sample_prompt_mode", "truncated"),
           cfg.get("sample_prompts", 2))
    if key not in cache:
        try:
            from model_io import load_corpus, sample_prompt_set
            cache[key] = dict(sample_prompt_set(key[1], load_corpus(key[0]), key[2]))
        except Exception as e:  # offline / no datasets: metrics degrade to '-'
            print(f"[refs] {key}: unavailable ({e})", file=sys.stderr)
            cache[key] = {}
    return cache[key]


def _self_check():
    clean = "the quick brown fox jumps over a lazy dog and runs away fast".split()
    loop = ("a b c " * 20).split()
    assert rep3(clean) == 0.0, rep3(clean)
    assert rep3(loop) > 0.9, rep3(loop)
    assert summarize([{"prompt": "p", "completion": "p " + "x y " * 100}])[1] == 1
    assert distinct2(clean) == 1.0, distinct2(clean)
    assert distinct2(loop) < 0.1, distinct2(loop)
    assert summarize([])[2] == 0
    two = ("the game sold well in japan with an unexpected success in europe. "
           "the game sold well in japan with an unexpected success in asia.")
    diff = ("the quick brown fox jumps over the lazy dog today. "
            "we then walked home together quietly.")
    assert sent_dup(diff) == 0.0, sent_dup(diff)
    assert sent_dup(two) == 0.5, sent_dup(two)
    assert spam_ratio(["hello", "2010"]) == 0.0
    assert spam_ratio(["hello", "world", "2010", "||||", "[[#1021265|]]"]) == 0.4
    assert lang_consistency("the game began", "the game sold well in japan") == 1.0
    assert lang_consistency("the game began", "das spiel ist gut und falsch") == 0.0
    assert rouge_l(clean, clean) == 1.0 and rouge_l(clean, ["zzz"]) == 0.0
    assert content_overlap("game sold well today", "the game sold well today") == 1.0
    assert all(x != x for x in quality_summarize([]))
    q = quality_summarize([{"prompt": "p", "completion": "p the game sold well"}])
    assert q[3] is None and q[4] is None, q


def main(runs_dir="runs"):
    _self_check()
    print("| run | arm | rep3 ctl | rep3 cmp | loops ctl | loops cmp "
          "| rep3 cmp (sampled) | loops cmp (sampled) | distinct2 cmp (sampled) |")
    print("|---|---|---|---|---|---|---|---|---|")
    ref_cache, qrows = {}, []
    for report in sorted(Path(runs_dir).glob("*/report.json")):
        if not re.search(r"_np\d+_gen\d+", report.parent.name):
            continue
        rep = json.loads(report.read_text())
        base = summarize(rep.get("baseline", {}).get("samples", []))
        coll = summarize(rep.get("collapsed", {}).get("samples", []))
        samp = summarize(rep.get("collapsed", {}).get("samples_sampled", []))
        arm = rep.get("collapse", {}).get("merge") or rep.get("config", {}).get("merge", "?")
        name = report.parent.name
        samp_cols = (f"{samp[0]:.2f} | {samp[1]}/{samp[2]} | {samp[3]:.2f}"
                     if samp[2] else "- | - | -")
        print(f"| {name} | {arm} | {base[0]:.2f} | {coll[0]:.2f} "
              f"| {base[1]}/{base[2]} | {coll[1]}/{coll[2]} | {samp_cols} |")
        refs = _references(rep.get("config", {}), ref_cache)
        for decode, key in (("greedy", "samples"), ("sampled", "samples_sampled")):
            for side in ("baseline", "collapsed"):
                sm = rep.get(side, {}).get(key, [])
                if sm:
                    qrows.append((name, decode, side, quality_summarize(sm, refs)))

    def pair(a, b):
        f = lambda v: "--" if v is None or v != v else f"{v:.2f}"
        return f"{f(a)}->{f(b)}"

    print()
    print("| run | decode | sent-dup ctl->cmp | spam ctl->cmp | lang ctl->cmp "
          "| rougeL ctl->cmp | on-topic ctl->cmp |")
    print("|---|---|---|---|---|---|---|")
    by = {}
    for name, decode, side, q in qrows:
        by.setdefault((name, decode), {})[side] = q
    for (name, decode), sides in by.items():
        if "baseline" in sides and "collapsed" in sides:
            cells = " | ".join(pair(a, b)
                               for a, b in zip(sides["baseline"], sides["collapsed"]))
            print(f"| {name} | {decode} | {cells} |")


if __name__ == "__main__":
    main(*sys.argv[1:])
