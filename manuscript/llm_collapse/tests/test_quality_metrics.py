# test_quality_metrics.py -- generation-quality metrics of the audit (what
# rep3/distinct2 cannot see) and the prompt-set naming they run on.
import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))  # this study folder

from config import RunConfig
from model_io import _sentence_pairs, sample_prompt_set
from rep3_audit import _self_check, quality_summarize


def test_quality_metrics_self_check():
    _self_check()


def test_prompt_mode_is_self_naming():
    assert RunConfig().name() == RunConfig(sample_prompt_mode="truncated").name()
    assert RunConfig(sample_prompt_mode="both").name().endswith("_pboth")
    assert RunConfig(sample_prompt_mode="sentences").name().endswith("_psentences")


def test_truncated_prompt_set_matches_historical_rows():
    texts = ["A" * 700, "B" * 700]
    pairs = sample_prompt_set("truncated", texts, 2)
    assert [p for p, _ in pairs] == ["A" * 40, "B" * 40]
    assert pairs[0][1] == "A" * 600


def test_sentence_pairs_are_prompt_plus_reference():
    para = "One full first sentence here. The rest of the paragraph is the reference."
    assert _sentence_pairs([para, "Too short."], 2) == [
        ("One full first sentence here.", "The rest of the paragraph is the reference.")]


def test_quality_without_reference_has_no_ref_columns():
    q = quality_summarize([{"prompt": "p", "completion": "p the game sold well"}])
    assert q[3] is None and q[4] is None
