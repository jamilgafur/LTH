# model_io.py -- load decoder LLMs for the collapse study and provide the
# offline calibration corpus. Two sources:
#   toy: a tiny random pre-LN GPT (torch-only) for smoke tests, no downloads;
#   HF:  any AutoModelForCausalLM with a homogeneous decoder-layer stack.
# The forward contract is HF's: model(input_ids=..., labels=...) -> .loss/.logits
# and model.generate(...); the toy model implements the same surface.
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# repo root on sys.path so `pyPrune` imports without installation
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import get_model_config

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


class ByteTokenizer:
    """Minimal offline tokenizer for the toy model: bytes -> ids 2..257."""

    pad_token_id = 0
    eos_token_id = 1
    vocab_size = 258

    def encode(self, text: str) -> List[int]:
        return [b + 2 for b in text.encode("utf-8")]

    def decode(self, ids) -> str:
        return bytes([int(i) - 2 for i in ids if int(i) >= 2]).decode("utf-8", "ignore")


class TinyBlock(nn.Module):
    """Pre-LN decoder block: x + attn(ln1(x)); x + mlp(ln2(x))."""

    def __init__(self, d: int, heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, attn_mask=None):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=attn_mask, need_weights=False)
        x = x + a
        return x + self.mlp(self.ln2(x))


class TinyLM(nn.Module):
    """Tiny random GPT for offline runs. HF-like: config.num_hidden_layers,
    forward(input_ids, labels) -> (loss, logits), greedy generate()."""

    def __init__(self, vocab: int = 258, d: int = 64, layers: int = 6,
                 heads: int = 4, max_len: int = 512):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.layers = nn.ModuleList([TinyBlock(d, heads) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.config = SimpleNamespace(num_hidden_layers=layers, vocab_size=vocab)

    def _causal_mask(self, n, device):
        return torch.triu(torch.ones(n, n, dtype=torch.bool, device=device), 1)

    def forward(self, input_ids, labels=None):
        n = input_ids.shape[1]
        x = self.embed(input_ids) + self.pos(torch.arange(n, device=input_ids.device))
        mask = self._causal_mask(n, input_ids.device)
        for layer in self.layers:
            x = layer(x, mask)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                   labels[:, 1:].reshape(-1))
        return SimpleNamespace(loss=loss, logits=logits)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=32, do_sample=False,
                 temperature: float = 1.0, top_p: float = 1.0):
        out = input_ids
        for _ in range(max_new_tokens):
            logits = self(out).logits[:, -1]
            if not do_sample:
                nxt = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / max(temperature, 1e-5)
                probs = logits.softmax(-1)
                if top_p < 1.0:  # nucleus: smallest set with mass >= top_p
                    sp, idx = probs.sort(-1, descending=True)
                    keep = (sp.cumsum(-1) - sp) < top_p
                    mask = torch.zeros_like(probs, dtype=torch.bool).scatter_(-1, idx, keep)
                    probs = probs.masked_fill(~mask, 0.0)
                    probs = probs / probs.sum(-1, keepdim=True)
                nxt = torch.multinomial(probs, 1)
            out = torch.cat([out, nxt], dim=1)
        return out


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def load_model(model_name: str, device: str = "auto", dtype: str = None,
               seed: int = 0) -> Tuple:
    """Return (model, tokenizer, load_report) ready for inference. `dtype`
    overrides the registry entry when given; `seed` fixes the toy model's
    random weights."""
    entry = get_model_config(model_name)
    dtype = dtype or entry.get("dtype", "float32")
    torch_dtype = DTYPES[dtype]
    dev = resolve_device(device)

    if entry.get("build") == "toy":
        torch.manual_seed(seed)  # reproducible random toy weights
        model = TinyLM().to(torch_dtype)
        tokenizer = ByteTokenizer()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(entry["hf_id"])
        model = AutoModelForCausalLM.from_pretrained(entry["hf_id"], torch_dtype=torch_dtype)
    model.to(dev).eval()
    report = {"model": model_name, "dtype": dtype, "device": str(dev),
              "params": sum(p.numel() for p in model.parameters())}
    return model, tokenizer, report


def load_corpus(path: str = "data/corpus.txt") -> List[str]:
    """Non-empty calibration / recovery lines. A path reads the file; the
    name `wikitext2` takes the WikiText-2 TRAIN split (the held-out eval uses
    the test split, so recovery training and evaluation never share text).
    shortcut: the 40-line data/corpus.txt is a fixture for tests/toy runs
    only -- recovery training on it is memorization, not recovery; the sweep
    passes --corpus wikitext2, upgrade to a larger corpus (C4 samples) for
    production-scale recovery."""
    if path == "wikitext2":
        from datasets import load_dataset  # heavy import, keep local
        # hub ids must be namespaced: bare "wikitext" is rejected by `datasets`
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        lines = [ln.strip() for ln in ds["text"] if ln.strip()]
    elif path == "wikitext2-test":
        # TEST split: sample prompts / reference continuations only, never
        # recovery training text (the train split is that)
        from datasets import load_dataset  # heavy import, keep local
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
        lines = [ln.strip() for ln in ds["text"] if ln.strip()]
    elif path == "wikitext2+qa":
        # recovery/KD mix: WikiText-2 + SQuAD extractive QA so recovery also
        # sees exam-like question/answer format. SQuAD is free-form RC, never
        # any multiple-choice eval set (mmlu/hellaswag/arc/piqa/winogrande):
        # no eval contamination. QA capped at 20% of the mix to keep the
        # language-modeling character of the corpus dominant.
        lines = load_corpus("wikitext2")
        from datasets import load_dataset  # heavy import, keep local
        ds = load_dataset("rajpurkar/squad", split="train")
        qa = [f"question: {q}\nanswer: {a['text'][0]}"
              for q, a in zip(ds["question"], ds["answers"]) if a["text"]]
        lines += qa[: len(lines) // 4]
    else:
        lines = [ln.strip() for ln in Path(path).read_text().splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"corpus {path} is empty")
    return lines


def _sentence_pairs(paras: List[str], n: int) -> List[Tuple[str, str]]:
    """(first full sentence, the paragraph's remaining text) pairs."""
    out = []
    for para in paras:
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        if len(sents) < 2 or len(sents[0]) < 20:
            continue
        out.append((sents[0], " ".join(sents[1:])[:600]))
        if len(out) >= n:
            break
    return out


def sample_prompt_set(mode: str, texts: List[str], n: int) -> List[Tuple[str, str]]:
    """(prompt, reference continuation) pairs for the generation audit.
    `truncated` is the historical set (first 40 chars of corpus paragraphs) so
    old rows stay comparable; `sentences` takes full first sentences of
    held-out WikiText-2 TEST paragraphs paired with their real continuations
    (never recovery text); `both` concatenates the two sets."""
    pairs = ([(t[:40], t[40:640]) for t in texts[:n]]
             if mode in ("truncated", "both") else [])
    if mode in ("sentences", "both"):
        pairs += _sentence_pairs(load_corpus("wikitext2-test"), n)
    return pairs
