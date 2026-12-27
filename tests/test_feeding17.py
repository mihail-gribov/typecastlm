"""decider-mini 1.7 feeding, read from prompt.json keys (Inola Decider Open 1.8.4): position marks of a score, `{marks}` in the ask line,
the independent unsure head of a three-answer question; a prompt.json without the keys reads as before."""
import math

import pytest

from typecastlm.reading import Reading

FRAME = "<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n"
SYS = "You are a decision function inside a program."
C17 = {"system": SYS, "format_two": "", "body": "<state>\n{state}\n</state>\n\nQuestion: {question}\n",
       "means_two": "True means: {true}\nFalse means: {false}\n\nTrue or False.", "tail": "Answer:", "max_state_tokens": 10 ** 6,
       "marks": {"system": SYS, "choice_ask": "{marks}.", "score_ask_digits": "{marks}."},
       "score_marks": "position", "score_levels": [2, 10], "unsure_head": "independent",
       "calibration": {"three_answers": {"temperature_with_unsure": 2.0, "unsure_temperature": 0.5, "unsure_offset": 1.0}}}


class R(Reading):
    def __init__(self, cfg): self.prompt_cfg, self.max_state_tokens = cfg, 10 ** 6
    def fold(self, s): return s
    def render(self, s, u): return FRAME.format(s=s, u=u)
    def has_mark(self, m): return True


def test_score_position_marks_and_ask_line():
    text, names, marks, _ = R(C17).prepare("st", {"type": "score", "instructions": "How good?",
                                                  "criteria": {"A": "excellent", "B": "good", "C": "fair"}})
    assert names == ["A", "B", "C"] and marks == ["0", "1", "2"]
    assert text.endswith("0. excellent\n1. good\n2. fair\n\n0, 1 or 2.<|im_end|>\n<|im_start|>assistant\nAnswer:")
    assert text.startswith(FRAME.format(s=SYS, u="")[:40])
    with pytest.raises(ValueError, match="from 2 to 10 levels, got 11"):
        R(C17).prepare("st", {"type": "score", "instructions": "x", "criteria": [str(i) for i in range(11)]})


def test_choice_ask_names_letters():
    text, *_ = R(C17).prepare("st", {"type": "choice", "instructions": "About?", "criteria": {"a": "x", "b": "y"}})
    assert "\nA. x\nB. y\n\nA or B.<|im_end|>" in text


def test_tfu_independent_unsure():
    p = R(C17).read("tfu", {"true": 2.0, "false": 0.0, "unsure": -1.0}, {})["probabilities"]
    pu = 1 / (1 + math.exp(-(-1.0 + 1.0) / 0.5))
    py = (1 - pu) / (1 + math.exp(-(2.0 - 0.0) / 2.0))
    assert abs(p["unsure"] - pu) < 1e-12 and abs(p["true"] - py) < 1e-12 and abs(sum(p.values()) - 1) < 1e-12


def test_without_keys_reads_as_before():
    old = {k: v for k, v in C17.items() if k not in ("score_marks", "score_levels", "unsure_head")}
    old["calibration"] = {"three_answers": {"temperature": 1.0}}
    p = R(old).read("tfu", {"true": 1.0, "false": 0.0, "unsure": 0.0}, {})["probabilities"]
    e = [math.e, 1, 1]
    assert abs(p["true"] - e[0] / sum(e)) < 1e-12
    _, _, marks, _ = R(old).prepare("st", {"type": "score", "instructions": "x", "criteria": {"1": "a", "2": "b"}})
    assert marks == ["1", "2"]
