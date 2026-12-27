"""The service: loads the model once, answers questions about documents.

This is the half that carries the weights. It is installed on purpose — `pip install
typecastlm[server]` — because the client must stay light, and the two rarely live on the same
machine.

    typecastlm-serve --model mihailgribov/typecastlm-qwen3.5-3.8b --port 8000

The model name is the only thing it needs: the weights come from the Hub on first start and are
cached, and the prompt comes with them (`prompt.json` beside the weights). That is deliberate —
the wording and the weights were measured together, and keeping the wording here instead would let
the two drift apart.

Every flag has an environment variable of the same name under `TYPECASTLM_` (`TYPECASTLM_MODEL`,
`TYPECASTLM_PORT`, `TYPECASTLM_API_KEY`, …), which is how the Docker image is configured: the
container runs `typecastlm-serve` with no arguments and reads its environment.

Where the trunk runs is a choice, `--backend`: `local` loads the weights into this process,
`llama` reads a llama-server that holds the GGUF, `openai` any server with `/v1/embeddings`
that returns the vector raw. The API is the same in front of all three; the head, the wording
and the reading are this package's whichever it is (`typecastlm.reading`).

The routes, the request body, the answer objects and the error codes are the Jev API's, field for
field, so a client written against that interface reaches this service by changing the base URL:
`POST /v1/systemone` answers questions, `GET /v1/models` names the checkpoint, a bearer token
guards both. Added rather than changed: the question type `tfu`, `logits` on every answer, the
checkpoint's `calibration` on the body, and `/health` for the deployment itself.

    POST /v1/systemone
    {"state": "...", "questions": {"is_urgent": {"type": "noul", "instructions": "...",
                                                 "criteria": {"true": "...", "false": "..."}}}}
    -> {"model": "...",
        "answers": {"is_urgent": {"type": "noul", "noul": 0.95,
                                  "logits": {"true": 3.1, "false": -0.4, "unsure": -2.2}}},
        "usage": {"input_tokens": 307, "output_tokens": 0}, "calibration": {...}}

The whole contract is in `docs/API.md`.
"""
import argparse
import datetime as _dt
import gc
import json
import math
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from .reading import QuestionError, Reading

DEFAULT_MODEL = "mihailgribov/typecastlm-qwen3.5-3.8b"
DEFAULT_QUEUE = 32
BACKENDS = ("local", "llama", "openai", "jev")
CONFIG_FIELDS = ("backend", "model", "device", "dtype", "max_state_tokens", "prompt",
                 "backend_endpoint", "backend_key")


def env(name: str, default=None) -> str | None:
    """`TYPECASTLM_<NAME>`, or the default. Empty counts as unset, so a compose file may pass
    every variable through and leave the ones it does not care about blank."""
    return os.environ.get(f"TYPECASTLM_{name}") or default


def split_tag(model: str) -> tuple[str, str]:
    """`repository:tag` into its two halves. One repository holds the model in every form —
    the safetensors weights, the GGUF files, the head, the wording — and the tag says which form
    is meant: none for the weights, `Q8_0` or `BF16` for a GGUF, the way `llama-server -hf`
    takes it. A path keeps its colons: only a Hub id of the shape `owner/name:tag` is split."""
    if ":" in model and not model.startswith(("/", ".", "~")) and model.count("/") == 1:
        repo, tag = model.rsplit(":", 1)
        return repo, tag
    return model, ""


def short_name(model: str) -> str:
    """The name a checkpoint answers under: the last path segment, so a Hub id and a directory
    give the same word and the answer never carries a filesystem path."""
    return split_tag(model)[0].rstrip("/").split("/")[-1] or model


class Reader(Reading):
    """The model, its prompt, and one method that turns a question into three numbers.

    The prompt and the reading of logits are `Reading`'s; what is here is the weights: the
    tokenizer that folds and renders, the trunk, and the head rows."""

    def __init__(self, model: str = DEFAULT_MODEL, device: str = "auto",
                 dtype: str = "bfloat16", max_state_tokens: int | None = None,
                 strict: bool = True, prompt: str | Path | None = None):
        import torch

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if not str(device).startswith("cuda") or env("NO_FLA"):
            self._without_fla()              # off the GPU always; on it, to compare or to debug

        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model)
        net = AutoModelForSequenceClassification.from_pretrained(
            model, dtype=getattr(torch, dtype), device_map=device)
        self._bind(model, net, tok, max_state_tokens, strict, prompt)

    @classmethod
    def around(cls, net, tok, model: str | None = None, max_state_tokens: int | None = None,
               strict: bool = True, prompt: str | Path | None = None) -> "Reader":
        """A reader around weights that are already loaded, e.g. by a transformers pipeline.

        `model` is the directory or Hub id the weights came from: `prompt.json` and `head.json`
        are read from there, as when the reader loads the weights itself."""
        self = cls.__new__(cls)
        self._bind(model or net.config._name_or_path, net, tok, max_state_tokens, strict, prompt)
        return self

    def _bind(self, model: str, net, tok, max_state_tokens, strict, prompt) -> None:
        import torch

        self.torch, self.name = torch, model
        self.served = short_name(model)
        self.tok = tok
        self.tok.padding_side = "right"          # the head reads the rightmost non-pad token
        self.model = net.eval()
        self.model.requires_grad_(False)
        self.device = next(self.model.parameters()).device
        self.labels = [self.model.config.id2label[i] for i in range(self.model.config.num_labels)]
        self.col = {name: i for i, name in enumerate(self.labels)}
        self.marks = {n[len("mark_"):]: i for n, i in self.col.items()
                      if n.startswith("mark_")}
        # A head trained per question kind (decider-mini 1.6.0: other true/false rows for noul and tfu, other mark rows for choice and
        # score) carries them as extra labels `<kind>:<name>` after the 39 shared ones; a reader of an earlier version ignores them
        # (they are neither the first three nor `mark_*`) and reads the shared rows. Without such labels every kind reads the shared rows.
        self.kinded: dict = {}
        for n, i in self.col.items():
            if ":" in n:
                k, nm = n.split(":", 1)
                self.kinded.setdefault(k, {})[nm] = i
        self._rows: dict = {}                    # (kind or None, mark) -> the rows that read it
        self._tied = bool(getattr(self.model.config, "tie_word_embeddings", True))
        self._extra = self._head_rows(model)     # an untied checkpoint may give a mark several rows (head.json); score.weight holds one per label
        self.prompt_cfg, self.prompt_source = self._prompt(model, prompt)
        self.max_state_tokens = max_state_tokens or self.prompt_cfg["max_state_tokens"]
        limit = getattr(self.model.config, "max_position_embeddings", None)
        if limit and self.max_state_tokens > limit:
            raise ValueError(f"--max-state-tokens {self.max_state_tokens} is past what the model "
                             f"can attend to ({limit} positions)")
        self.check(strict=strict)

    @staticmethod
    def _without_fla() -> None:
        """Off the GPU, the linear-attention kernels must stay out of sight.

        `flash-linear-attention` is what makes the hybrid trunk fast on CUDA, and transformers
        picks it up whenever the package can be imported. Its kernels are Triton, and on a CPU
        tensor they fail with `0 active drivers` instead of falling back. Hiding the package
        before transformers looks for it sends the trunk down its torch path, which is slow and
        correct — the only kind of CPU service there is.
        """
        if sys.modules.get("fla") is not None and "fla" in sys.modules:
            return                               # already imported: nothing to hide any more
        sys.modules["fla"] = None                # find_spec() and import both answer "absent"

    def check(self, strict: bool = True) -> list[str]:
        """Is this checkpoint the thing the clients are written against?

        A model with two outputs loses `unsure` without a word, and one whose labels sit in
        another order swaps yes and no — both keep answering, plausibly, and wrongly. So the
        shape is checked once at startup and the process refuses to serve a mismatch.
        """
        bad = []
        if not hasattr(self.model, "score"):
            bad.append(f"not a sequence classifier: {type(self.model).__name__} has no `score`")
        n = len(self.labels)
        if n < 3:
            bad.append(f"the clients read at least three outputs, this model has {n}: "
                       f"{self.labels}")
        elif tuple(n.lower() for n in self.labels[:3]) != self.EXPECTED:
            bad.append(f"the first three labels are {self.labels[:3]}, expected "
                       f"{list(self.EXPECTED)} in that order — the order is what carries the "
                       "meaning")
        if not self.marks:
            # A tied model reads marks from the embedding too, so a head without `mark_*` rows
            # still answers a choice here. It is not the documented checkpoint, though: through the
            # plain `text-classification` pipeline such a model can only answer yes or no.
            bad.append("no `mark_*` outputs: this is not the checkpoint the clients document")
        missing = [f for f in self.PROMPT_FIELDS if f not in self.prompt_cfg]
        if missing:
            bad.append(f"prompt.json is missing {missing}")
        # A partial calibration is worse than none: the client reads a missing mode at
        # temperature 1.0 without noticing.
        cal = self.prompt_cfg.get("calibration") or {}
        modes = {"verdict", "three_answers", "choice", "scale"}
        have = modes & set(cal)
        if cal and have != modes:
            bad.append(f"calibration covers {sorted(have)}; the client expects {sorted(modes)}, "
                       "and reads a missing mode at temperature 1.0")
        w = getattr(getattr(self.model, "score", None), "weight", None)
        if w is not None and w.shape[0] != n:
            bad.append(f"head has {w.shape[0]} rows against {n} labels")
        if bad and strict:
            raise ValueError("this checkpoint does not fit the interface:\n  - "
                             + "\n  - ".join(bad))
        return bad

    @staticmethod
    def _prompt(model: str, override: str | Path | None) -> tuple[dict, str]:
        """Which wording to use, and where it came from.

        Two sources, and which one is in play has to stay visible. The measured wording ships
        beside the weights: the numbers in the model card are true of THAT wording and of no
        other. An override replaces it on purpose — a different question style, another language
        — and from then on the card's numbers describe something else, which is why the source is
        reported in `/health` rather than quietly assumed.

        There is no third. A checkpoint without the file is an error, not an occasion to reach for
        a copy lying around: substituting a wording is exactly the kind of change that breaks
        nothing and invalidates everything measured. `model/prompt.json` is there to be copied
        and passed on purpose, never picked up on its own.
        """
        if override:
            return json.loads(Path(override).read_text(encoding="utf-8")), f"override: {override}"
        p = Path(model) / "prompt.json"
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8")), "model directory"
        try:
            from huggingface_hub import hf_hub_download

            path = Path(hf_hub_download(model, "prompt.json"))
            return json.loads(path.read_text(encoding="utf-8")), "model repository"
        except Exception as e:
            raise FileNotFoundError(
                f"{model} ships no prompt.json ({type(e).__name__}), and there is no default to "
                f"fall back on: the wording is part of what was measured. Pass one with "
                f"--prompt (see model/prompt.json in the typecastlm repository)") from e

    def release_date(self) -> str:
        """The checkpoint's `release_date` from `prompt.json` when it carries one, else the day
        its `config.json` was written — a download date for a Hub checkpoint, which is why the
        key is the honest source and the file date only the fallback."""
        if self.prompt_cfg.get("release_date"):
            return str(self.prompt_cfg["release_date"])
        try:
            from transformers.utils import cached_file

            stamp = Path(cached_file(self.name, "config.json")).stat().st_mtime
            return _dt.date.fromtimestamp(stamp).isoformat()
        except Exception:                        # no config on disk: the date is unknown
            return "unknown"

    def describe(self) -> dict:
        return {"backend": "local", "model": self.name, "labels": self.labels,
                "device": str(self.device), "dtype": str(next(self.model.parameters()).dtype),
                "prompt": self.prompt_source}

    def fold(self, state: str) -> str:
        ids = self.tok.encode(state, add_special_tokens=False)
        if len(ids) <= self.max_state_tokens:
            return state
        half = self.max_state_tokens // 2
        return (self.tok.decode(ids[:half], skip_special_tokens=True) + " […] "
                + self.tok.decode(ids[-half:], skip_special_tokens=True))

    def render(self, system: str, user: str) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
        except TypeError:
            return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def has_mark(self, mark: str) -> bool:
        return self.mark_rows(mark) is not None

    def _yn_index(self, kind: str | None) -> list[int]:
        """The head's rows of the three answers for this kind: its own `<kind>:true/false/unsure` when the checkpoint has them, else
        the shared first three."""
        own = self.kinded.get(kind or "", {})
        return [own[n] for n in self.EXPECTED] if all(n in own for n in self.EXPECTED) else [0, 1, 2]

    def _yn(self, h, kind: str | None):
        """Logits of the three answers (true, false, unsure) from the trunk's last state(s), read with this kind's rows."""
        return self.model.score(h.to(self.model.score.weight.dtype)).float()[..., self._yn_index(kind)]

    def _head_rows(self, model: str) -> dict:
        """Marks that have more than one row in `head.json`, for an UNTIED checkpoint only: mark -> [rows, hidden].

        A checkpoint keeps one row per label in `score.weight` (the sequence classifier's shape). One that was trained with two rows per
        mark (the two spellings of a letter, read by the stronger) lists them all in `head.json`, and they are used here. A tied model reads
        its marks from the embeddings as before, and a head.json with one row per mark changes nothing: every earlier checkpoint reads as it did."""
        if self._tied:
            return {}
        p = Path(model) / "head.json"
        if not p.exists():
            try:
                from huggingface_hub import hf_hub_download
                p = Path(hf_hub_download(model, "head.json"))
            except Exception:
                return {}
        rows = json.loads(p.read_text(encoding="utf-8")).get("rows", {})
        hidden = self.model.score.weight.shape[1]
        return {n[len("mark_"):]: self.torch.tensor(r, dtype=self.torch.float32) for n, r in rows.items()
                if n.startswith("mark_") and len(r) > 1 and all(len(x) == hidden for x in r)}

    def mark_rows(self, mark: str, kind: str | None = None):
        """The directions that read this mark, or None if there are none.

        A mark is read by the head: its `mark_*` row is the vector the model writes that mark
        with. In a tied model the embedding is that same output matrix, so the mark's other
        surface forms (`" A"` and `"A"`, usually both single tokens of different strength) are
        rows of it too, and a mark past the head is still readable from there. The strongest row
        is read, never their mean: averaging mixes an exact measurement with its weak copies
        (0.858 against 0.873 on ARC). An untied model has only the head's row.
        """
        own = self.kinded.get(kind or "", {}).get("mark_" + mark)
        if own is not None:                      # this kind's own row; the shared ones are another kind's
            if (kind, mark) not in self._rows:
                self._rows[(kind, mark)] = self.model.score.weight[own].float()[None]
            return self._rows[(kind, mark)]
        if mark not in self._rows and mark in self._extra:
            self._rows[mark] = self._extra[mark].to(self.device)
        if mark not in self._rows:
            rows = []
            if mark in self.marks:
                rows.append(self.model.score.weight[self.marks[mark]].float())
            if self._tied:
                ids = [t[0] for t in (self.tok(x, add_special_tokens=False)["input_ids"]
                                      for x in (" " + mark, mark)) if len(t) == 1]
                emb = self.model.get_input_embeddings().weight
                for e in (emb[i].float() for i in ids):     # the head's row is one of them
                    if not any(self.torch.equal(e, r) for r in rows):
                        rows.append(e)
            self._rows[mark] = self.torch.stack(rows) if rows else None
        return self._rows[mark]

    def answer(self, state, q: dict) -> tuple[dict, int]:
        """One question. Shares `prepare` with the bundle path."""
        text, keys, marks, legend = self.prepare(state, q)
        enc = self.tok([text], return_tensors="pt", add_special_tokens=False).to(self.device)
        with self.torch.no_grad():
            h = self.model.model(**enc).last_hidden_state[0, -1].float()
        out = self._answer_from(h, q, keys, marks, legend)
        return out, int(enc["attention_mask"].sum())

    def _answer_from(self, h, q: dict, keys, marks, legend) -> dict:
        """The answer body from the trunk's last state: the head's three rows for a yes/no
        question, the marks' rows for a choice or a rubric."""
        with self.torch.no_grad():
            kind = self.kind_of(q)
            if marks is None:                    # the three answers always have head rows
                z = self._yn(h, kind).cpu()
            else:
                z = self.torch.tensor([float((self.mark_rows(m, kind) @ h).max()) for m in marks])
        logits = {k: float(v) for k, v in zip(keys, z)}
        out = self.read(kind, logits, legend, marks)
        out["logits"] = logits
        return out

    def _mark_matrix(self, kind: str | None = None):
        """Every mark's rows (this kind's when the head has them) stacked into one matrix, and each mark's slice of it: a batch of
        marks questions is read with one product instead of one per mark and row."""
        key = kind if any(n.startswith("mark_") for n in self.kinded.get(kind or "", {})) else None
        if not hasattr(self, "_marks_by"):
            self._marks_by = {}
        if key not in self._marks_by:
            rows, at = [], {}
            for c in dict.fromkeys(self.ORDINAL + self.LETTERS):
                m = self.mark_rows(c, key)
                if m is not None:
                    at[c] = (sum(len(x) for x in rows), len(m))
                    rows.append(m)
            self._marks_by[key] = (self.torch.cat(rows).to(self.device) if rows else None, at)
        return self._marks_by[key]

    def read_rows(self, ids: list[list[int]], marks: list[list[str] | None],
                  kinds: list[str] | None = None) -> list[list[float]]:
        """Prompts of any questions, one right-padded pass: each row's logits, in the order of its
        answer names — the three answers for a yes/no question, its marks for the others. The
        verdict goes through `score` as `_answer_from` reads it; marks take the strongest row."""
        T = self.torch
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        width = max(map(len, ids))
        with T.no_grad():
            batch = T.tensor([x + [pad] * (width - len(x)) for x in ids], device=self.device)
            h = self.model.model(input_ids=batch).last_hidden_state
            h = h[T.arange(len(ids), device=self.device),
                  T.tensor([len(x) - 1 for x in ids], device=self.device)]
            out: list = [None] * len(ids)
            kinds = kinds or [None] * len(ids)
            for kd in dict.fromkeys(kinds):      # one product per kind: a kind may have rows of its own
                yn = [i for i, m in enumerate(marks) if m is None and kinds[i] == kd]
                if yn:
                    Z = self._yn(h[yn], kd).cpu()
                    for i, z in zip(yn, Z.tolist()):
                        out[i] = z
                mk = [i for i, m in enumerate(marks) if m is not None and kinds[i] == kd]
                if mk:
                    W, at = self._mark_matrix(kd)
                    Z = (h[mk].float() @ W.T).cpu()
                    for i, z in zip(mk, Z):
                        out[i] = [float(z[at[m][0]: at[m][0] + at[m][1]].max()) for m in marks[i]]
        return out

    BATCH_ROWS = 16                             # tails read at once from one copy of the cache

    def answer_many(self, state, questions: dict) -> tuple[dict, int]:
        """Several questions about one state: the state is read once.

        Every question's prompt is tokenised whole; within a family — the two-criteria prompts,
        or the marked ones, which carry another system line — the longest common token prefix is
        run once with a cache, and the tails are read as one right-padded batch continuing from
        a copy of that cache, each row at its own last token. The hybrid trunk's linear layers
        are continued from the cached state by the patch in `typecastlm.local`; against clean
        passes the reading moves by 0.005 in probability on average, 0.02 at the 95th percentile.
        `usage` counts the prefix once and every tail, which is what the state costs.
        """
        if len(questions) < 2:
            return super().answer_many(state, questions)
        from .local import _expand_cache, _install_continuation

        prepared = {}
        for key, q in questions.items():
            if not isinstance(q, dict):
                raise QuestionError(key, "a question is an object with `type`, `instructions` "
                                         "and `criteria`")
            try:
                prepared[key] = self.prepare(state, q)
            except ValueError as e:
                raise QuestionError(key, str(e)) from e
        families: dict[bool, list[str]] = {}
        for key, (_, _, marks, _) in prepared.items():
            families.setdefault(marks is None, []).append(key)
        out, tokens = {}, 0
        for keys in families.values():
            ids = [self.tok(prepared[k][0], add_special_tokens=False)["input_ids"] for k in keys]
            n = min(map(len, ids)) - 1           # every tail keeps at least its last token
            for i in range(n):
                if any(x[i] != ids[0][i] for x in ids):
                    n = i
                    break
            if len(keys) == 1 or n < 16:         # nothing worth sharing
                for k in keys:
                    ans, t = self.answer(state, questions[k])
                    out[k], tokens = ans, tokens + t
                continue
            import copy
            import sys

            mod = sys.modules[type(self.model.model).__module__]
            _install_continuation(mod)
            dev = self.device
            with self.torch.no_grad():
                cache = mod.Qwen3_5DynamicCache(self.model.model.config)
                self.model.model(input_ids=self.torch.tensor([ids[0][:n]], device=dev),
                                 past_key_values=cache, use_cache=True)
                tails = [x[n:] for x in ids]
                pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
                lasts = []
                for at in range(0, len(tails), self.BATCH_ROWS):
                    chunk = tails[at: at + self.BATCH_ROWS]
                    c = cache if at + self.BATCH_ROWS >= len(tails) else copy.deepcopy(cache)
                    _expand_cache(c, len(chunk))
                    width = max(map(len, chunk))
                    batch = self.torch.tensor([t + [pad] * (width - len(t)) for t in chunk],
                                              device=dev)
                    h = self.model.model(input_ids=batch, past_key_values=c,
                                         use_cache=True).last_hidden_state
                    rows = self.torch.arange(len(chunk), device=dev)
                    ends = self.torch.tensor([len(t) - 1 for t in chunk], device=dev)
                    lasts.extend(h[rows, ends].float())
            tokens += n + sum(map(len, tails))
            for k, h in zip(keys, lasts):
                _, qkeys, marks, legend = prepared[k]
                out[k] = self._answer_from(h, questions[k], qkeys, marks, legend)
        return {k: out[k] for k in questions}, tokens

    def answer_many(self, state, questions: dict) -> tuple[dict, int]:
        """Several questions, the state read once (`shared_state`), like the API this follows.

        Yes/no questions and marks questions are worded differently from the first line, so each
        kind is a batch of its own over the same state. The tokens reported are the ones read:
        the shared prefix once per batch, and every tail."""
        if len(questions) < 2:
            return super().answer_many(state, questions)
        prepared: dict = {}
        for key, q in questions.items():
            if not isinstance(q, dict):
                raise QuestionError(key, "a question is an object with `type`, `instructions` "
                                         "and `criteria`")
            try:
                prepared[key] = (self.kind_of(q), *self.prepare(state, q))
            except ValueError as e:
                raise QuestionError(key, str(e)) from e
        from . import shared_state             # torch: only once there is a bundle to read

        groups: dict = {}
        for key, p in prepared.items():
            groups.setdefault(p[3] is None, []).append(key)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        out, tokens = {}, 0
        for verdict, keys in groups.items():
            ids = [self.tok(prepared[k][1], add_special_tokens=False)["input_ids"] for k in keys]
            with self.torch.no_grad():
                h, n = shared_state.last_hidden(self.model.model, ids, pad, self.device)
                if verdict:
                    Z = {kd: self._yn(h, kd).cpu() for kd in {prepared[k][0] for k in keys}}
            tokens += n
            for row, k in enumerate(keys):
                kind, _, names, marks, legend = prepared[k]
                if verdict:
                    z = Z[kind][row]
                else:
                    hr = h[row].float()
                    z = [float((self.mark_rows(m, kind) @ hr).max()) for m in marks]
                logits = {name: float(v) for name, v in zip(names, z)}
                out[k] = self.read(kind, logits, legend, marks) | {"logits": logits}
        return {k: out[k] for k in questions}, tokens


class Busy(Exception):
    """The waiting room is full; `wait` is how many seconds to suggest."""

    def __init__(self, wait: int):
        super().__init__(f"try again in {wait} s")
        self.wait = wait


class Gate:
    """One forward pass at a time, and a waiting room of a fixed size.

    The model is one. Two requests on the GPU at once do not finish sooner than one after the
    other — they compete for the same memory and the same cores — so a request holds the lock
    for its forward passes and the others wait in line. The line has an end: past `queue` of
    them, the next request is told to come back (529 with `Retry-After`) rather than queued
    without limit, because a queue with no end is a latency with no bound and the client's
    timeout fires anyway, after having done the work. `Retry-After` is the length of the line
    times the average request, which is what the caller would have waited.
    """

    def __init__(self, queue: int = DEFAULT_QUEUE, slots: int = 1):
        self.queue = max(0, int(queue))
        self.slots = max(1, int(slots))          # requests on the model at once: 1 for weights
                                                 # in this process, more for a server that has
                                                 # its own slots (llama-server) or is Jev
        self.sem = threading.BoundedSemaphore(self.slots)
        self._mu = threading.Lock()              # guards the counters below
        self.inflight = 0                        # running plus waiting
        self.running = 0
        self.served = 0
        self.avg = 0.0                           # seconds per request, an exponential mean
        self._t0 = threading.local()

    def __enter__(self):
        with self._mu:
            if self.inflight - self.slots + 1 > self.queue:
                raise Busy(max(1, math.ceil(self.inflight * (self.avg or 1.0) / self.slots)))
            self.inflight += 1
        self.sem.acquire()
        with self._mu:
            self.running += 1
        self._t0.value = time.perf_counter()
        return self

    def __exit__(self, *exc):
        dt = time.perf_counter() - self._t0.value
        self.sem.release()
        with self._mu:
            self.inflight -= 1
            self.running -= 1
            self.served += 1
            self.avg = dt if self.served == 1 else 0.9 * self.avg + 0.1 * dt
        return False

    class _Exclusive:
        """Every slot held at once: what a reader switch needs, so the swap happens between
        requests and never under one."""

        def __init__(self, gate):
            self.gate = gate

        def __enter__(self):
            for _ in range(self.gate.slots):
                self.gate.sem.acquire()

        def __exit__(self, *exc):
            for _ in range(self.gate.slots):
                self.gate.sem.release()
            return False

    @property
    def lock(self):
        return self._Exclusive(self)

    def load(self) -> dict:
        with self._mu:
            return {"busy": self.running > 0, "running": self.running, "slots": self.slots,
                    "waiting": max(0, self.inflight - self.running),
                    "queue": self.queue, "served": self.served,
                    "avg_ms": round(self.avg * 1000, 1)}


def _version() -> str:
    """The package's own number: one source, `typecastlm.__version__`, so a source tree and an
    installed copy of another version cannot disagree about what is serving."""
    from . import __version__

    return __version__


def make_reader(cfg: dict, strict: bool = True) -> Reading:
    """The reader a configuration names: the weights in this process, an embedding server, or
    Jev. Everything above this line is the same whichever it is."""
    backend = cfg.get("backend") or "local"
    model = cfg.get("model") or DEFAULT_MODEL
    repo, tag = split_tag(model)
    prompt = cfg.get("prompt") or None
    mst = int(cfg.get("max_state_tokens") or 0) or None
    if backend == "local":
        if tag:
            raise ValueError(f"{model}: the tag {tag!r} names a GGUF, which this process cannot "
                             "run — weights held here are the safetensors, without a tag; a "
                             "GGUF runs in an embedding server (backend llama or openai)")
        return Reader(repo, device=cfg.get("device") or "auto", dtype=cfg.get("dtype") or "bfloat16",
                      strict=strict, prompt=prompt, max_state_tokens=mst)
    if backend in ("llama", "openai"):
        from .embedding import EmbeddingReader

        # The trunk runs in the embedding server, from the GGUF the tag names; what is fetched
        # here is the rest of the model, from the same repository: the wording and the head.
        return EmbeddingReader(cfg.get("backend_endpoint") or "http://127.0.0.1:8080",
                               model=model, prompt=prompt, max_state_tokens=mst, api=backend,
                               api_key=cfg.get("backend_key") or "", check=strict)
    if backend == "jev":
        from .proxy import JevReader
        from .remote import JEV_ENDPOINT, JEV_MODEL

        return JevReader(cfg.get("backend_endpoint") or JEV_ENDPOINT,
                         api_key=cfg.get("backend_key") or "",
                         model=model if model != DEFAULT_MODEL else JEV_MODEL, check=strict)
    raise ValueError(f"backend is one of {BACKENDS}, not {backend!r}")


class Service:
    """The reader in use, the settings it came from, and the switch to another.

    A switch loads the new reader beside the old one — minutes, for weights from the Hub — and
    swaps under the model lock, so requests keep being answered by the old reader until the new
    one is ready and never by half of either. Settings that worked are written to the config
    file, which is read before the environment at the next start: what was chosen in `/admin` is
    the later decision. A service that starts without a working reader still starts, answers
    503 on `/v1`, and says in `/health` and `/admin` what is wrong, because a box whose model is
    not there yet is exactly the box someone needs to reach.
    """

    def __init__(self, reader: Reading | None = None, cfg: dict | None = None,
                 config_path: str | Path | None = None, strict: bool = True):
        self.reader, self.cfg = reader, dict(cfg or {})
        self.path = Path(config_path) if config_path else None
        self.strict = strict
        self.status = "ready" if reader is not None else "error"
        self.detail, self.since = "", time.time()
        self.last_error = ""
        self._mu = threading.Lock()

    @staticmethod
    def load(path: str | Path | None) -> dict:
        if not path or not Path(path).exists():
            return {}
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return {k: v for k, v in data.items() if k in CONFIG_FIELDS}
        except Exception:
            return {}

    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps({k: self.cfg.get(k) for k in CONFIG_FIELDS}, indent=1),
                             encoding="utf-8")
        try:
            self.path.chmod(0o600)               # the file holds the upstream key
        except OSError:
            pass

    def settings(self) -> dict:
        out = {k: self.cfg.get(k) for k in CONFIG_FIELDS}
        out["backend_key_set"] = bool(out.pop("backend_key", ""))
        out["backend_key"] = ""
        out["backend"] = out["backend"] or "local"
        out["model"] = out["model"] or DEFAULT_MODEL
        out["device"], out["dtype"] = out["device"] or "auto", out["dtype"] or "bfloat16"
        out["backend_endpoint"] = out["backend_endpoint"] or ""
        return out

    def state(self) -> dict:
        return {"status": self.status, "detail": self.detail or self.last_error,
                "since": self.since, "settings": self.settings()}

    def apply(self, changes: dict, gate: "Gate") -> None:
        """Start the switch; `state()` says how it goes."""
        with self._mu:
            if self.status == "loading":
                raise RuntimeError("a switch is already in progress")
            cfg = dict(self.cfg)
            for k in CONFIG_FIELDS:
                if k in changes and changes[k] is not None and (k != "backend_key" or changes[k]):
                    cfg[k] = changes[k]
            if cfg.get("backend") not in BACKENDS:
                raise ValueError(f"backend is one of {BACKENDS}, not {cfg.get('backend')!r}")
            self.status, self.since = "loading", time.time()
            self.detail = f"starting the {cfg.get('backend')} backend for {cfg.get('model') or DEFAULT_MODEL}"
        threading.Thread(target=self._switch, args=(cfg, gate), daemon=True).start()

    def _switch(self, cfg: dict, gate: "Gate") -> None:
        try:
            new = make_reader(cfg, strict=self.strict)
        except Exception as e:
            self.last_error = f"switch failed: {type(e).__name__}: {str(e)[:300]}"
            self.status = "ready" if self.reader is not None else "error"
            self.detail, self.since = "", time.time()
            return
        with gate.lock:
            old, self.reader, self.cfg = self.reader, new, cfg
        self.status, self.detail, self.last_error, self.since = "ready", "", "", time.time()
        self.save()
        if getattr(old, "batcher", None) is not None:
            old.batcher.close()                  # its worker holds the old weights otherwise
        del old
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


def build_app(reader, api_key: str | list[str] | set[str] = "", queue: int = DEFAULT_QUEUE,
              concurrency: int | None = None, batch: int = 1):
    """The Jev API, served from your own weights — or from an embedding server, or from Jev.

    The routes, the request body, the answer objects and the error codes are that API's; a client
    written against it reaches this service by changing the base URL. What is added rather than
    changed: the question type `tfu`, a `logits` field on every answer, the checkpoint's
    `calibration` on the body, `/health`, and `/admin` — a page that shows the three ways the
    model can be behind this address and switches between them.

    `reader` is a `Reading` or a `Service` holding one. `api_key` is one token or several (a
    list, or one string with commas): any of them opens the `/v1` and `/admin` routes, and
    without any the service answers anyone who can reach the port. `/health` and the `/admin`
    page itself never ask for a key.

    `batch` above 1 pools single-question requests on weights held here into shared forward
    passes of up to that many rows (`typecastlm.batching`); the requests on the model at once are
    then as many, since they wait at the batcher rather than at the gate.
    """
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.responses import HTMLResponse
    from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

    from .remote import ApiError
    from .schema import (RESPONSES, Health, ModelMetadataList, Status, SystemOneRequest,
                         SystemOneResponse)

    svc = reader if isinstance(reader, Service) else Service(reader)
    keys = api_key.split(",") if isinstance(api_key, str) else list(api_key)
    keys = {k.strip() for k in keys if k and k.strip()}
    # One request at a time on weights held here — two on one GPU do not finish sooner — and
    # several on a backend that queues for itself: a llama-server has its slots, Jev its own
    # capacity, and serialising them here would only add a line in front of theirs.
    batch = max(1, int(batch or 1))
    if concurrency is None:
        concurrency = (batch if (svc.cfg.get("backend") or "local") == "local" else 8)
    gate = Gate(queue, slots=concurrency)
    made = threading.Lock()                      # one batcher per reader, a switch gets its own

    def batcher(r: Reading):
        if batch < 2 or not isinstance(r, Reader):
            return None
        with made:
            if getattr(r, "batcher", None) is None:
                from .batching import Batcher

                r.batcher = Batcher(r, max_rows=batch)
            return r.batcher

    app = FastAPI(
        title="typecastlm", version=_version(),
        description="A Jev-class decision model with open weights, behind the Jev API: ask the "
                    "material a closed question, get a probability back. Send the key as "
                    "`Authorization: Bearer <key>` when the service asks for one; `GET /health` "
                    "never does. The reference with the reasoning behind each field is docs/API.md.",
        license_info={"name": "Apache-2.0"})

    # A dependency rather than a check inside the handler: dependencies are solved before the
    # body is validated, so a request without a key hears 401 whatever else is wrong with it,
    # as it does from the API this copies — and the schema shows the lock.
    bearer = HTTPBearer(auto_error=False, description="The key the service was started with.")

    def authorize(cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> None:
        if keys and (cred is None or cred.credentials.strip() not in keys):
            raise HTTPException(401, "Missing or invalid API key. Check the `Authorization` "
                                     "header.")

    def refuse(msg: str, *loc) -> HTTPException:
        # The shape FastAPI gives a body that does not parse, so a caller reads one form of 422
        # whether the request was malformed or merely could not be asked.
        return HTTPException(422, detail=[{"loc": ["body", *loc], "msg": msg,
                                           "type": "value_error"}])

    def current() -> Reading:
        if svc.reader is None:
            raise HTTPException(503, f"no model is loaded ({svc.state()['detail'] or svc.status}); "
                                     "see /admin")
        return svc.reader

    @app.middleware("http")
    async def tag(request: Request, call_next):
        # A request id ties a client's log line to the server's; the caller's is kept, one is
        # minted otherwise. The timing is the whole request as the server saw it, queue included.
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-Id"] = rid
        response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - t0) * 1000:.1f}"
        return response

    @app.get("/health", response_model=Health, tags=["deployment"],
             summary="Which model, where, in what form, with which wording")
    def health() -> dict:
        st = svc.state()
        r = svc.reader
        if r is None:
            desc = {"backend": svc.cfg.get("backend") or "local",
                    "model": svc.cfg.get("model") or DEFAULT_MODEL, "labels": [], "device": "",
                    "dtype": "", "prompt": ""}
            body = {**desc, "name": "", "max_state_tokens": 0, "calibration": {},
                    "checks": [st["detail"] or "no model is loaded"]}
        else:
            body = {**r.describe(), "name": r.served, "max_state_tokens": r.max_state_tokens,
                    "calibration": r.prompt_cfg.get("calibration", {}),
                    "checks": r.check(strict=False) or "ok"}
        b = getattr(r, "batcher", None)
        load = gate.load() | ({"batch": b.load()} if b is not None else {})
        return {**body, "auth": bool(keys), "load": load, "version": app.version,
                "status": st["status"], "status_detail": st["detail"]}

    guarded = dict(dependencies=[Depends(authorize)], tags=["v1"])

    @app.get("/v1/models", response_model=ModelMetadataList,
             responses={401: RESPONSES[401], 503: RESPONSES[503]},
             summary="The model this service holds, and its alias", **guarded)
    def models() -> dict:
        return {"models": current().metadata()}

    @app.post("/v1/systemone", response_model=SystemOneResponse, responses=RESPONSES,
              summary="Answer questions about one piece of material", **guarded)
    @app.post("/v1/typecast", response_model=SystemOneResponse, responses=RESPONSES,
              summary="The same route under its 1.0.0 name", deprecated=True, **guarded)
    def systemone(req: SystemOneRequest) -> dict:
        """Answer one or more questions about the content supplied in `state`.

        Question types may be mixed in one request. Answers come back under the names the
        questions were sent under, each of the type its question has. The state is read once
        for the bundle: the questions' common prefix runs once and their tails continue from
        it, so `usage` counts the state once and each question's tail.
        """
        r = current()
        questions = {k: q.model_dump() for k, q in req.questions.items()}
        try:
            with gate:
                b = batcher(r)
                answers, tokens = (b or r.answer_many)(req.state, questions)
        except Busy as e:
            raise HTTPException(529, f"The service is at capacity ({gate.queue} waiting); "
                                     f"{e}.", headers={"Retry-After": str(e.wait)}) from e
        except QuestionError as e:
            raise refuse(str(e), "questions", e.key) from e
        except ValueError as e:
            raise refuse(str(e)) from e
        except ApiError as e:                   # the upstream refused: its status, its words
            raise HTTPException(e.status if 400 <= e.status < 500 else 502,
                                f"upstream: {e.message}") from e
        # `model`, `answers` and `usage` are the Jev body. `calibration` is ours: it belongs to the
        # checkpoint, and a client should not have to guess the temperature its numbers were read
        # at. Nothing is generated here, so `output_tokens` is zero and stays zero.
        return {"model": getattr(r, "upstream_model", r.served), "answers": answers,
                "usage": {"input_tokens": tokens, "output_tokens": 0},
                "calibration": r.prompt_cfg.get("calibration", {})}

    # -- the page: the three ways the model can be behind this address, and the switch ----------

    page = Path(__file__).with_name("admin.html")

    @app.get("/admin", response_class=HTMLResponse, include_in_schema=False)
    def admin_page() -> str:
        return page.read_text(encoding="utf-8")

    admin = dict(dependencies=[Depends(authorize)], tags=["admin"])

    @app.get("/admin/config", response_model=Status, responses={401: RESPONSES[401]},
             summary="Where the model is, and how the switch is going", **admin)
    def admin_config() -> dict:
        return svc.state()

    @app.post("/admin/config", response_model=Status, responses={401: RESPONSES[401]},
              summary="Switch backend or model; the old one answers until the new one is ready",
              **admin)
    def admin_apply(changes: dict) -> dict:
        try:
            svc.apply(changes, gate)
        except (ValueError, RuntimeError) as e:
            raise HTTPException(409 if "progress" in str(e) else 422, str(e)) from e
        return svc.state()

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="typecastlm-serve",
        description="Serve the Jev API from your own weights, from an embedding server, or in "
                    "front of Jev. Every flag can also be set as TYPECASTLM_<FLAG> in the "
                    "environment, which is how the Docker image runs; /admin switches at runtime.")
    # Settings that /admin may change later are left None here when neither a flag nor the
    # environment gives them, so that what was chosen in /admin can fill them in.
    ap.add_argument("--model", default=env("MODEL"),
                    help="repo id on the Hub, or a directory; for --backend jev the upstream model")
    ap.add_argument("--host", default=env("HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(env("PORT", "8000")))
    ap.add_argument("--device", default=env("DEVICE"), help="auto, cuda or cpu (default auto)")
    ap.add_argument("--dtype", default=env("DTYPE"), help="default bfloat16")
    ap.add_argument("--max-state-tokens", type=int,
                    default=int(env("MAX_STATE_TOKENS", "0")) or None,
                    help="how many state tokens to read in full; longer states are folded in the middle")
    ap.add_argument("--prompt", default=env("PROMPT"),
                    help="your own template instead of the one shipped with the weights (same fields)")
    ap.add_argument("--no-strict", action="store_true", default=bool(env("NO_STRICT")),
                    help="serve a mismatched checkpoint anyway — for debugging only")
    ap.add_argument("--api-key", default=env("API_KEY", ""),
                    help="require this bearer token (several: separated by commas); without it "
                         "the service answers anyone who can reach the port")
    ap.add_argument("--queue", type=int, default=int(env("QUEUE", str(DEFAULT_QUEUE))),
                    help="how many requests may wait for the model before the next one is told "
                         "to retry (529 with Retry-After)")
    ap.add_argument("--concurrency", type=int, default=int(env("CONCURRENCY", "0")) or None,
                    help="requests on the backend at once: 1 for weights in this process (the "
                         "default there), 8 for an embedding server or Jev (their default)")
    ap.add_argument("--backend", default=env("BACKEND"), choices=list(BACKENDS),
                    help="where the model is: `local` loads the weights here (torch); `llama` "
                         "reads a llama-server holding the GGUF; `openai` any server with "
                         "/v1/embeddings that returns the vector raw; `jev` proxies TypeSafe's Jev")
    ap.add_argument("--backend-endpoint", default=env("BACKEND_ENDPOINT"),
                    help="address of the embedding server or the upstream API")
    ap.add_argument("--backend-key", default=env("BACKEND_KEY") or os.environ.get("TYPESAFE_API_KEY"),
                    help="bearer token that server asks for, if any")
    ap.add_argument("--config", default=env("CONFIG"),
                    help="file the settings chosen in /admin are kept in; a flag or a variable "
                         "given here wins, the file fills in the rest")
    ap.add_argument("--batch", type=int, default=int(env("BATCH", "1")),
                    help="local backend: read up to this many single-question requests in one "
                         "forward pass (1, the default, reads them one by one)")
    a = ap.parse_args(argv)

    try:
        import uvicorn
    except ImportError:                                          # pragma: no cover
        print("the service needs the extra: pip install \"typecastlm[server]\"\n"
              "to run the model in your own process instead, without HTTP: "
              "pip install \"typecastlm[local]\" and use typecastlm.Reader", file=sys.stderr)
        return 2

    # Three tiers: a flag or a variable given now, then what /admin chose last time, then the
    # built-in defaults. A deployment that says nothing keeps its /admin choices across restarts;
    # one that names a backend in its environment gets that backend.
    given = {"backend": a.backend, "model": a.model, "device": a.device, "dtype": a.dtype,
             "max_state_tokens": a.max_state_tokens, "prompt": a.prompt,
             "backend_endpoint": a.backend_endpoint, "backend_key": a.backend_key}
    saved = Service.load(a.config)
    cfg = {k: given[k] if given[k] not in (None, "") else saved.get(k) for k in CONFIG_FIELDS}
    used = [k for k in CONFIG_FIELDS if given[k] in (None, "") and saved.get(k) not in (None, "")]
    if used:
        print(f"from {a.config}: {', '.join(k for k in used if k != 'backend_key')}", flush=True)
    cfg["backend"] = cfg["backend"] or "local"
    if cfg["backend"] == "jev" and cfg["model"] in (None, "", DEFAULT_MODEL):
        from .remote import JEV_MODEL

        cfg["model"] = JEV_MODEL                 # the upstream's name, not our checkpoint's
    cfg["model"] = cfg["model"] or DEFAULT_MODEL
    cfg["backend_endpoint"] = cfg["backend_endpoint"] or ""
    print(f"typecastlm {_version()}: {cfg['backend']} backend, {cfg['model']}"
          + (f" at {cfg['backend_endpoint']}" if cfg['backend_endpoint'] else "") + " …", flush=True)
    t0 = time.perf_counter()
    svc = Service(None, cfg, a.config, strict=not a.no_strict)
    try:
        svc.reader = make_reader(cfg, strict=not a.no_strict)
        svc.status = "ready"
    except Exception as e:
        svc.last_error = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"NO MODEL: {svc.last_error}\n  the service starts anyway: /v1 answers 503, "
              f"/admin on http://{a.host}:{a.port}/admin lets you fix the settings", flush=True)
    if svc.reader is not None:
        d = svc.reader.describe()
        print(f"ready in {time.perf_counter() - t0:.1f} s; prompt: {d['prompt']}; "
              f"context {svc.reader.max_state_tokens} tokens", flush=True)
        print(f"checks: {svc.reader.check(strict=False) or 'ok'}", flush=True)
        print(f"ready on {a.host}:{a.port} as {svc.reader.served}; {len(d['labels'])} labels; "
              f"{d['backend']} on {d['device']}; auth {'on' if a.api_key else 'OFF'}; "
              f"queue {a.queue}", flush=True)
    uvicorn.run(build_app(svc, api_key=a.api_key, queue=a.queue, concurrency=a.concurrency,
                          batch=a.batch),
                host=a.host, port=a.port, log_level="info")
    return 0


if __name__ == "__main__":                                       # pragma: no cover
    raise SystemExit(main())
