# config.py -- registry of decoder LLMs and collapse settings for the study.
# One entry per (model x collapse span x merge policy) combination = one paper run.
from dataclasses import dataclass, asdict
from typing import Optional, Dict, Any, List

# ---------------------------------------------------------------------------
# Model registry. Add new decoder LLMs here; anything loadable by
# AutoModelForCausalLM with a homogeneous decoder-layer stack works.
# ---------------------------------------------------------------------------
MODEL_REGISTRY: Dict[str, Dict[str, Any]] = {
    # Offline toy model: tiny random GPT built from this repo (torch-only).
    # Used for smoke tests and pipeline development (no download, CPU-fast).
    "toy-lm": {
        "build": "toy",
        "dtype": "float32",
    },
    "opt-350m": {
        "hf_id": "facebook/opt-350m",
        "dtype": "float16",
    },
    "pythia-410m": {
        "hf_id": "EleutherAI/pythia-410m",
        "dtype": "float16",
    },
    "tinyllama-1.1b": {
        "hf_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "dtype": "float16",
    },
    "qwen2.5-3b": {  # ungated 3B: the scale step above the 1B models
        "hf_id": "Qwen/Qwen2.5-3B",
        "dtype": "float16",
    },
    "qwen2.5-7b": {  # ungated 7B: fp16 fits one H100-80GB (teacher+student ~37GB peak)
        "hf_id": "Qwen/Qwen2.5-7B",
        "dtype": "float16",
    },
    "qwen2.5-14b": {  # ungated 14B: the scaling endpoint (teacher+student ~56GB fp16)
        "hf_id": "Qwen/Qwen2.5-14B",
        "dtype": "float16",
    },
    "mistral-nemo-12b": {  # 14B-class, non-Qwen: MistralMLP gate/up/down sandwich
        "hf_id": "mistralai/Mistral-Nemo-Base-2407",
        "dtype": "float16",
    },
    "pythia-12b": {  # 14B-class, non-Qwen: GPTNeoX mlp.dense_h_to_4h sandwich
        "hf_id": "EleutherAI/pythia-12b",
        "dtype": "float16",
    },
    "llama-2-7b": {
        "hf_id": "meta-llama/Llama-2-7b-hf",
        "dtype": "float16",
    },
}


@dataclass
class RunConfig:
    """Everything one paper run needs. Maps 1:1 onto runs/<run_name>/ output."""
    model: str = "toy-lm"
    span_policy: str = "variance"     # variance | relevance | random | tiling
                                      # | none (control arm: collapse nothing)
    variance_tol: float = 0.25        # margin above the sliding-window local mean
    collapse_width: int = 2           # span width (relevance/random/tiling policies)
    w_max: int = 3                    # dose cap per span (variance policy chunking)
    kl_max: float = 1.0               # acceptance gate: max virtual-bypass KL (nats)
    score_min: float = 0.0            # acceptance gate: min Collapse Score
    budget_frac: float = 0.25         # dose budget: max fraction of layers collapsed
    stem_frac: float = 0.1            # depth gate: stem fraction (soft score demotion)
    collapse_start: Optional[int] = None  # fixed span start (default: auto)
    collapse_mode: str = "merge"      # merge: one collapsed layer per span
                                      # drop: remove the span outright (baseline)
    merge: str = "mean"               # mean | middle | first | last
    replacement: Optional[str] = None  # dotted path to a user model class that
                                       # replaces each collapsed span (overrides merge)
    fit_steps: int = 300              # fit each collapsed layer to the span it
                                      # replaces before recovery (Transfer's
                                      # function-preserving surrogate init);
                                      # 0 = blind weight merge (historical arm)
    fit_lr: float = 1e-3              # AdamW lr of that per-layer fit
    span_loss: str = "rel"            # fit loss: "rel" (historical) | "chan"
                                      # ("chan": per-channel relative MSE, the
                                      # anti-smoothing fit)
    surrogate_ratio: float = 0.0      # replace each collapsed span with one
                                      # shrunken decoder layer (FFN width ratio,
                                      # e.g. 0.25); 0 = off (merge/drop arms)
    surrogate_init: str = "random"    # shrunken-FFN init: 'random' (historical)
                                      # | 'mag' = keep the trained sandwich's
                                      # top units by L2 norm (weight-preserving)
    tail_frac: float = 0.15           # depth gate: fraction of the stack top
                                      # demoted in span ranking (damage probe:
                                      # late spans are the fragile ones);
                                      # 0 = no tail protection (historical arm)
    pretrain_steps: int = 0           # train the baseline before evaluating (random-init models)
    finetune_steps: int = 0           # post-collapse fine-tuning steps (recovery)
    finetune_lr: float = 2e-5         # 1e-4 full-param destroyed the base models
                                      # in 500 steps (control arm: 8x held-out ppl)
    distill_lambda: float = 1.0       # CE + lambda*KL(pre-collapse model || student);
                                      # 0 disables (and skips the teacher copy)
    kd_on_policy: float = 0.0         # fraction of recovery steps that distill on the
                                      # student's OWN generated continuations
                                      # (LLM-QAT: teacher-forced-only recovery leaves
                                      # the repetition attractor untrained); 0 = old
    on_policy_len: int = 256          # tokens per on-policy window (prefix+generated),
                                      # 256 = the length the generation audit loops at
    on_policy_kl: str = "sum"         # on-policy KL scale: "sum" (historical,
                                      # batchmean over positions) | "mean" (per-token,
                                      # keeps the corrective gradient at CE scale)
    finetune_trainable: Optional[str] = None  # comma list of name substrings to
                                       # train (e.g. 'norm,bias'); None = all
    corpus: str = "data/corpus.txt"   # calibration / recovery text (NOT eval)
    max_length: int = 128             # tokens per calibration / training window
    eval_source: str = "wikitext2"    # held-out eval: 'wikitext2' or 'local:<file>'
    eval_windows: int = 64            # held-out windows for perplexity
    eval_max_length: int = 512        # tokens per held-out eval window
    bench_tasks: str = "hellaswag,arc_easy,arc_challenge,piqa,winogrande"  # '' = skip
    bench_limit: Optional[int] = None  # cap items per zero-shot task
    max_new_tokens: int = 32          # tokens generated for qualitative samples
    sample_prompts: int = 2           # qualitative sample count (generation audit)
    sample_prompt_mode: str = "truncated"  # prompt set: truncated|sentences|both
    seed: int = 42
    stack: Optional[str] = None         # decoder stack path (e.g. 'decoder.block')
    device: str = "auto"                # auto | cpu | cuda
    dtype: Optional[str] = None         # float32 | float16 | bfloat16 (default: registry)
    out_dir: str = "runs"
    run_name: Optional[str] = None
    skip_existing: bool = False
    wandb: bool = False                 # log metrics to Weights & Biases
    wandb_project: str = "lth-llm-collapse"

    def name(self) -> str:
        if self.run_name:
            return self.run_name
        tail = "control" if self.span_policy == "none" else \
            (f"tol{self.variance_tol}" if self.span_policy == "variance"
             else f"bi{self.budget_frac}" if self.span_policy == "shortgpt"
             else f"width{self.collapse_width}")
        merge = "drop" if self.collapse_mode == "drop" else \
            ("surrogate" if self.surrogate_ratio else self.merge)
        name = f"{self.model}_{self.span_policy}_{tail}_{merge}"
        if self.replacement:
            name += f"_{self.replacement.split('.')[-1]}"
        # budget in the name: runs of the same arm with different recovery
        # training / eval budgets are different data points, never one folder
        name += f"_ft{self.finetune_steps}_ev{self.eval_windows}"
        # non-default behavior is always self-naming: runs of the improved
        # algorithm can never share a folder with a historical blind-merge run
        if self.fit_steps:
            name += f"_fit{self.fit_steps}"
        if self.span_loss != "rel":  # the chan fit must never overwrite rel cells
            name += f"_sl{self.span_loss}"
        if self.corpus not in ("wikitext2", "data/corpus.txt"):
            # recovery corpus is data: a QA-mix cell must never share a folder
            # with the wikitext2 recipe (historical corpora keep their names)
            name += "_corpus-" + self.corpus.replace("/", "-")
        if self.tail_frac:
            name += f"_tail{self.tail_frac}"
        if self.surrogate_ratio:
            name += f"_sr{self.surrogate_ratio}"
        if self.surrogate_init != "random":
            name += f"_si{self.surrogate_init}"
        if self.seed != 42:  # default-seed runs keep their historical names
            name += f"_s{self.seed}"
        if self.finetune_trainable:  # BitFit runs must not overwrite full-ft runs
            name += "_" + self.finetune_trainable.replace(",", "-")
        if self.kd_on_policy:  # on-policy recovery must never overwrite CE-only cells
            name += f"_kdo{self.kd_on_policy:g}"
            if self.on_policy_len != 256:
                name += f"_opl{self.on_policy_len}"
            if self.on_policy_kl != "sum":  # mean-KL cells must not clobber sum-KL ones
                name += f"_okl{self.on_policy_kl}"
        if (self.sample_prompts, self.max_new_tokens) != (2, 32):
            # generation-audit runs re-execute a cell for long multi-prompt
            # samples; they must never share a folder with the base run
            name += f"_np{self.sample_prompts}_gen{self.max_new_tokens}"
        if self.sample_prompt_mode != "truncated":
            # non-historical prompt sets must never overwrite historical rows
            name += f"_p{self.sample_prompt_mode}"
        # shortgpt's dose knob is already self-named by bi{budget} above; the
        # gate knobs (kl/score/w) do not apply to it
        if self.span_policy != "shortgpt" and \
                (self.kl_max, self.score_min, self.budget_frac, self.w_max) != (1.0, 0.0, 0.25, 3):
            name += f"_g{self.kl_max}-{self.score_min}-b{self.budget_frac}-w{self.w_max}"
        return name.replace("/", "-")

    def to_dict(self) -> dict:
        return asdict(self)


def get_model_config(name: str) -> dict:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model '{name}'. Known: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name]
