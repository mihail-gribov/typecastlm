"""Read this checkpoint in its four modes, one call each. Requires `transformers` only.

    noul(state, question, true, false)     -> {"p": {"yes","no"}, "logits"}
    tfu(state, question, true, false)      -> {"p": {"true","false","unsure"}, "verdict", "logits"}
    choice(state, question, options)       -> {"p": {option: prob}, "logits", "marks"}
    scale(state, question, levels)         -> same, for an ordinal rubric
    noul_many(state, questions)            -> one noul() result per question, the state read once

The names are the API's, which are Jev's where Jev has the mode; `ask` and `ask_many` still work
as the older names of `noul` and `noul_many`.

Options are marked `A..Z`, rubric levels with their own digits when those are single tokens,
otherwise with `0..9A..Z`. Reading holds to about six options and slips past twelve; rubrics
longer than ten levels read poorly. Probabilities use the per-mode temperature from
`prompt.json`; `logits` come back raw.

    from reader import Reader
    r = Reader("mihailgribov/typecastlm-qwen3.5-3.8b")
    r.noul(state, "Is the claim supported?", true="the material supports it",
           false="the material contradicts it")
    r.choice(state, "Which rule applies?", [("a", "…"), ("b", "…")])
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ORDINAL = "0123456789" + LETTERS
CHOICE_SYSTEM = "You answer with exactly one letter from the given list."


class Reader:
    def __init__(self, model: str, device: str = "cuda", dtype=torch.bfloat16):
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        path = Path(model)
        cfg_file = (path / "prompt.json") if path.is_dir() else Path(
            hf_hub_download(model, "prompt.json"))
        self.cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        self.tok = AutoTokenizer.from_pretrained(model)
        self.tok.padding_side = "right"
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model, dtype=dtype, device_map=device).eval()
        self.model.requires_grad_(False)
        self.trunk = self.model.model
        self.names = [self.model.config.id2label[i]
                      for i in range(self.model.config.num_labels)]
        self._rows: dict = {}                    # (kind or None, mark) -> the rows that read it
        # a head trained per question kind carries extra labels `<kind>:<name>` (see server.Reader); the shared rows otherwise
        self._kinded: dict = {}
        for i, n in enumerate(self.names):
            if ":" in n:
                k, nm = n.split(":", 1)
                self._kinded.setdefault(k, {})[nm] = i
        self._head = {n[len("mark_"):]: i for i, n in enumerate(self.names) if n.startswith("mark_")}
        self._tied = bool(getattr(self.model.config, "tie_word_embeddings", True))
        # The head emits one logit per answer and one per mark. A softmax over all of them is
        # meaningless — each mode normalises its own subset.
        self.cal = self.cfg.get("calibration", {})

    # -- prompt ---------------------------------------------------------------------------------
    def _fold(self, state: str) -> str:
        """Fold a state longer than `max_state_tokens` in the middle."""
        ids = self.tok.encode(state, add_special_tokens=False)
        n = self.cfg["max_state_tokens"]
        if len(ids) <= n:
            return state
        return (self.tok.decode(ids[: n // 2], skip_special_tokens=True) + " […] "
                + self.tok.decode(ids[-(n // 2):], skip_special_tokens=True))

    def _chat(self, system: str, body: str, tail: str) -> str:
        return self.tok.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": body}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False) + tail

    def _text(self, state: str, question: str, true: str, false: str) -> str:
        C = self.cfg
        body = (C["format_two"] + C["body"].format(state=state, question=question)
                + C["means_two"].format(true=true, false=false))
        return self._chat(C["system"], body, C["tail"])

    # -- marks ----------------------------------------------------------------------------------
    def _yn_index(self, kind: str) -> list[int]:
        own = self._kinded.get(kind, {})
        return [own[n] for n in ("true", "false", "unsure")] if all(n in own for n in ("true", "false", "unsure")) else [0, 1, 2]

    def _mark_rows(self, mark: str, kind: str | None = None) -> torch.Tensor | None:
        """The directions that read this mark, or None if there are none.

        A mark is read by the head: its `mark_*` row is the vector the model writes that mark
        with. In a tied model the embedding is that same output matrix, so the mark's other
        surface forms are rows of it too — `" A"` and `"A"` are usually both single tokens of
        different strength — and a mark the head does not carry is still readable from there.
        The strongest row is read, never their mean: the forms are nearly proportional but
        unequal, so averaging mixes an exact measurement with its weak copies (0.858 against
        0.873 on ARC). An untied model has only the head's row.
        """
        own = self._kinded.get(kind or "", {}).get("mark_" + mark)
        if own is not None:                      # this kind's own row
            if (kind, mark) not in self._rows:
                self._rows[(kind, mark)] = self.model.score.weight[own].float()[None]
            return self._rows[(kind, mark)]
        if mark not in self._rows:
            rows = []
            if mark in self._head:
                rows.append(self.model.score.weight[self._head[mark]].float())
            if self._tied:
                ids = [t[0] for t in (self.tok(x, add_special_tokens=False)["input_ids"]
                                      for x in (" " + mark, mark)) if len(t) == 1]
                emb = self.model.get_input_embeddings().weight
                for e in (emb[i].float() for i in ids):     # the head's row is one of them
                    if not any(torch.equal(e, r) for r in rows):
                        rows.append(e)
            self._rows[mark] = torch.stack(rows) if rows else None
        return self._rows[mark]

    def _marks_cfg(self, key: str, default: str, kind: str | None = None) -> str:
        """Wording of the marks mode. It travels with the weights, like the two-criteria one.

        A key under `marks.choice` or `marks.score` holds for that kind only, over the same key in
        `marks`; without either, the default — what every checkpoint before it was read with."""
        m = self.cfg.get("marks") or {}
        return (m.get(kind) or {}).get(key, m.get(key, default)) if kind else m.get(key, default)

    def _has_mark(self, mark: str) -> bool:
        return self._mark_rows(mark) is not None

    def _marks_for(self, ids: list[str], ordinal: bool) -> list[str]:
        """Marks for the options: a rubric's own digits when usable, else letters or `0..9A..Z`;
        with `score_marks: "position"` (decider-mini 1.7) a rubric's levels are 0..n-1 in order."""
        if ordinal and self.cfg.get("score_marks") == "position":
            lo, hi = self.cfg.get("score_levels", [2, 10])
            if not lo <= len(ids) <= hi:
                raise ValueError(f"a score takes from {lo} to {hi} levels, got {len(ids)}")
            return list("0123456789"[: len(ids)])
        if ordinal:
            own = [str(x) for x in ids]
            if len(own) <= 10 and all(x.isdigit() and len(x) == 1 and self._has_mark(x)
                                      for x in own):
                return own
            row = [c for c in ORDINAL if self._has_mark(c)]
        else:
            row = [c for c in LETTERS if self._has_mark(c)]
        if len(row) < len(ids):
            raise ValueError(f"{len(ids)} options but only {len(row)} single-token marks")
        return row[: len(ids)]

    # -- reading --------------------------------------------------------------------------------
    @torch.no_grad()
    def _last(self, text: str) -> torch.Tensor:
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to(self.model.device)
        return self.trunk(**enc).last_hidden_state[0, -1].float()

    def _temp(self, mode: str) -> float:
        return float((self.cal.get(mode) or {}).get("temperature", 1.0))

    def _verdict(self, z: list[float]) -> dict:
        """The two answers that decide the question, read against each other at the `verdict`
        temperature. The third output takes no part in this softmax: it is fitted and calibrated
        as its own mode, and mixing the two would read one of them at the other's temperature."""
        yes, no = (v / self._temp("verdict") for v in z[:2])
        sh = float((self.cal.get("verdict") or {}).get("shift", 0.0))   # true against false after the temperature, as reading.py
        yes, no = yes + sh / 2, no - sh / 2
        m = max(yes, no)
        ey, en = math.exp(yes - m), math.exp(no - m)
        return dict(p={"yes": ey / (ey + en), "no": en / (ey + en)},
                    logits=dict(zip(self.names[:2], z[:2])))

    def _ternary(self, z: list[float]) -> dict:
        """All three answers in one distribution, at the `three_answers` temperature; with
        `unsure_head: "independent"` (decider-mini 1.7) P(unsure) = σ((u + unsure_offset) /
        unsure_temperature) and true / false share the rest at `temperature_with_unsure`."""
        if self.cfg.get("unsure_head") == "independent":
            c = self.cal.get("three_answers") or {}
            pu = 1 / (1 + math.exp(-(z[2] + float(c.get("unsure_offset", 0.0)))
                                   / float(c.get("unsure_temperature", 1.0))))
            t, s = float(c.get("temperature_with_unsure", 1.0)), float(c.get("shift", 0.0))
            yes, no = z[0] / t + s / 2, z[1] / t - s / 2
            m = max(yes, no)
            ey, en = math.exp(yes - m), math.exp(no - m)
            p = dict(zip(self.names[:3], ((1 - pu) * ey / (ey + en), (1 - pu) * en / (ey + en), pu)))
            return dict(p=p, verdict=max(p, key=p.get), logits=dict(zip(self.names[:3], z)))
        w = [v / self._temp("three_answers") for v in z]
        sh = float((self.cal.get("three_answers") or {}).get("shift", 0.0))
        w[0], w[1] = w[0] + sh / 2, w[1] - sh / 2
        m = max(w)
        e = [math.exp(v - m) for v in w]
        s = sum(e)
        p = dict(zip(self.names[:3], (v / s for v in e)))
        return dict(p=p, verdict=max(p, key=p.get), logits=dict(zip(self.names[:3], z)))

    def _read(self, state: str, question: str, true: str, false: str, kind: str = "noul") -> list[float]:
        h = self._last(self._text(self._fold(state), question, true, false))
        return self.model.score(h.to(self.model.score.weight.dtype)).float()[self._yn_index(kind)].tolist()

    @torch.no_grad()
    def noul(self, state: str, question: str, true: str, false: str) -> dict:
        """One closed question, answered over the two criteria. For the third answer call `tfu`."""
        return self._verdict(self._read(state, question, true, false))

    @torch.no_grad()
    def tfu(self, state: str, question: str, true: str, false: str) -> dict:
        """The same question over three answers: the two criteria and `unsure`, which is what is
        left when neither fits. No third criterion is written for it."""
        return self._ternary(self._read(state, question, true, false, "tfu"))

    @torch.no_grad()
    def _pick(self, state: str, question: str, options: list[tuple[str, str]], ask: str,
              ordinal: bool) -> dict:
        marks = self._marks_for([o[0] for o in options], ordinal)
        kind = "score" if ordinal else "choice"
        # how an option is listed and how the answer opens are the checkpoint's wording too;
        # without the keys, `A. text` and the yes/no tail
        line = self._marks_cfg("option_line", "{mark}. {text}", kind)
        if ordinal and self.cfg.get("score_ordinal"):
            raise ValueError("this checkpoint reads a score as level thresholds (`score_ordinal`), "
                             "which this reader does not implement")
        # `{marks}` in the ask line names the allowed answers ("0, 1, 2 or 3"; decider-mini 1.7)
        named = marks[0] if len(marks) == 1 else ", ".join(marks[:-1]) + " or " + marks[-1]
        body = (f"<state>\n{self._fold(state)}\n</state>\n\n{question}\n\n"
                + "\n".join(line.format(mark=m, text=desc) for m, (_, desc) in zip(marks, options))
                + f"\n\n{ask.replace('{marks}', named)}")
        h = self._last(self._chat(self._marks_cfg("system", CHOICE_SYSTEM, kind), body,
                                  self._marks_cfg("tail", self.cfg.get("tail", "Answer: "), kind)))
        z = [float((self._mark_rows(m, kind) @ h.float()).max()) for m in marks]
        w = [v / self._temp("scale" if ordinal else "choice") for v in z]
        e = [math.exp(v - max(w)) for v in w]
        s = sum(e)
        ids = [o[0] for o in options]
        return dict(p=dict(zip(ids, (v / s for v in e))), logits=dict(zip(ids, z)),
                    marks=dict(zip(ids, marks)))

    def choice(self, state: str, question: str, options: list[tuple[str, str]]) -> dict:
        """Pick one of 2..26 options. `options` are `(name, description)`; names are yours and do
        not reach the prompt."""
        return self._pick(state, question, options,
                          self._marks_cfg("choice_ask", "Answer with one letter.", "choice"),
                          ordinal=False)

    def scale(self, state: str, question: str, levels: list[tuple[str, str]]) -> dict:
        """Pick a level of an ordinal rubric. `levels` are `(name, description)` in order."""
        marks = self._marks_for([k for k, _ in levels], ordinal=True)
        ask = (self._marks_cfg("score_ask_digits",
                               "Answer with the number of the level that rates it.", "score")
               if marks[0].isdigit()
               else self._marks_cfg("score_ask_marks",
                                    "Answer with the letter of the level that rates it.", "score"))
        return self._pick(state, question, levels, ask, ordinal=True)

    @torch.no_grad()
    def noul_many(self, state: str, questions: list[tuple[str, str, str]]) -> list[dict]:
        """Several `(question, true, false)` about one state, one `noul` result each.

        The state is read once. Every question's prompt is tokenised whole, the longest common
        token prefix is run with a cache, and the tails are read as one batch continuing from a
        copy of that cache. Tails are right-padded: the trunk is causal, so padding after a row's
        last token cannot reach it, and each row is read at its own last token.
        """
        state = self._fold(state)
        texts = [self._text(state, q, t, f) for q, t, f in questions]
        ids = [self.tok(x, add_special_tokens=False)["input_ids"] for x in texts]
        n = min(len(x) for x in ids) - 1      # every tail keeps at least its last token
        for k in range(n):
            if any(x[k] != ids[0][k] for x in ids):
                n = k
                break
        dev = self.model.device
        cache = self._new_cache()
        self.trunk(input_ids=torch.tensor([ids[0][:n]], device=dev), past_key_values=cache,
                   use_cache=True)
        _expand_cache(cache, len(ids))
        tails = [x[n:] for x in ids]
        width = max(map(len, tails))
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        batch = torch.tensor([t + [pad] * (width - len(t)) for t in tails], device=dev)
        h = self.trunk(input_ids=batch, past_key_values=cache, use_cache=True).last_hidden_state
        last = h[torch.arange(len(tails), device=dev),
                 torch.tensor([len(t) - 1 for t in tails], device=dev)]
        z = self.model.score(last.to(self.model.score.weight.dtype)).float()[:, self._yn_index("noul")].tolist()
        return [self._verdict(v) for v in z]

    def _new_cache(self):
        """An empty cache of the trunk's own class; installs the linear-layer continuation."""
        import sys
        mod = sys.modules[type(self.trunk).__module__]
        _install_continuation(mod)
        return mod.Qwen3_5DynamicCache(self.trunk.config)

    # The names these two carried in 1.0.0.
    ask = noul
    ask_many = noul_many


# -- continuing a hybrid trunk from a cache -----------------------------------------------------
# transformers continues the linear-attention (gated delta) layers from a cache only one token at
# a time: a longer chunk restarts the convolution and the recurrence from zero, which is why a
# shared prefix used to read differently from a clean pass. The patch below continues both from
# the cached state, for any chunk length.

def _expand_cache(cache, rows: int) -> None:
    """Repeat a batch-1 cache to `rows` rows, in place."""
    for name in ("key_cache", "value_cache", "conv_states", "recurrent_states"):
        lst = getattr(cache, name)
        for i, t in enumerate(lst):
            if t is not None:
                lst[i] = t.expand(rows, *t.shape[1:]).contiguous()


def _install_continuation(mod) -> None:
    cls = mod.Qwen3_5GatedDeltaNet
    if getattr(cls, "_continues_chunks", False):
        return
    plain = cls.forward
    F = torch.nn.functional

    def forward(self, hidden_states, cache_params=None, cache_position=None, attention_mask=None):
        B, L, _ = hidden_states.shape
        if (cache_params is None or not cache_params.has_previous_state or L == 1
                or cache_params.conv_states[self.layer_idx] is None):
            return plain(self, hidden_states, cache_params=cache_params,
                         cache_position=cache_position, attention_mask=attention_mask)
        i, K = self.layer_idx, self.conv_kernel_size
        mixed = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(B, L, -1, self.head_v_dim)
        b, a = self.in_proj_b(hidden_states), self.in_proj_a(hidden_states)
        x = torch.cat([cache_params.conv_states[i][:, :, -(K - 1):].to(mixed.dtype), mixed], -1)
        cache_params.conv_states[i] = x[:, :, -K:].contiguous()
        mixed = F.silu(F.conv1d(x, self.conv1d.weight, None, groups=self.conv_dim)).transpose(1, 2)
        q, k, v = torch.split(mixed, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(B, L, -1, self.head_k_dim)
        k = k.reshape(B, L, -1, self.head_k_dim)
        v = v.reshape(B, L, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        if self.num_v_heads // self.num_k_heads > 1:
            q = q.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
            k = k.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        out, state = self.chunk_gated_delta_rule(
            q, k, v, g=g, beta=beta, initial_state=cache_params.recurrent_states[i],
            output_final_state=True, use_qk_l2norm_in_kernel=True)
        cache_params.recurrent_states[i] = state
        out = self.norm(out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        return self.out_proj(out.reshape(B, L, -1))

    cls.forward = forward
    cls._continues_chunks = True
