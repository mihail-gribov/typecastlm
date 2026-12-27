# Changelog

## 1.4.0 (package) — 2026-12-27

- The decider-mini 1.7 feeding, switched on by keys of `prompt.json` (the first such checkpoint is Inola Decider Open 1.8.4): `score_marks: "position"` shows a rubric's levels to the model as `0..n-1` in the caller's order and refuses a rubric outside `score_levels`; `{marks}` in `marks.choice_ask` / `marks.score_ask_digits` names the allowed answers ("A, B or C"); `unsure_head: "independent"` reads `unsure` of a three-answer question as its own head, P(unsure) = σ((u + unsure_offset) / unsure_temperature), true and false sharing the rest at `temperature_with_unsure`. Both readers (`reading.py`, `local.py`); `score_ordinal` (level thresholds) is refused, not read. On 6 704 questions of the decider-mini 1.8 validation set the prompt equals the trainer's character for character, and a 1.6.0 `prompt.json` builds the same prompts as before. `local.py` now applies the calibration `shift` too, as `reading.py` does.

- A head trained per question kind: a checkpoint may carry, after its 39 shared labels, extra labels `<kind>:<name>` — `tfu:true`, `tfu:false`, `tfu:unsure`, `score:mark_A`, … — and the readers (`server.Reader`, `local`, the embedding route through `head.json`, the batcher) read that kind's own rows, the shared ones for every kind and mark without them. The first such checkpoint is Inola Decider Open 1.6.0 (other yes/no rows for the three-answer question, other mark rows for rubrics than for choices). Earlier readers ignore the extra labels and read the shared rows; earlier checkpoints read exactly as before.

## 1.3.0 (package) — 2026-11-16

- The `decision` task of transformers' `pipeline`: `import typecastlm.pipeline` (or `import typecastlm` after transformers) registers it, and `pipeline("decision", model=…)` answers `decide(state, question)` for all four question types with the reader's own prompt, rows and calibration. `Reader.around(model, tokenizer)` builds a reader around weights that are already loaded.
- A checkpoint may write the answer slot in its chat template and ship an empty `tail` in `prompt.json`; the readers append nothing then, and plain `messages` sent to a server that applies the template read the same numbers. No change in the package: earlier releases read such a checkpoint correctly.

- `prompt.json` calibration may carry an optional `shift` per mode (`verdict`, `three_answers`): it moves `true` against `false` in logit units after the temperature (the odds change by e^shift; `unsure` is not touched). Absent means 0, so every earlier checkpoint reads exactly as before.

## 1.4.0 — 2026-10-07

- The model's head and calibration refit, with separation first: AUC 0.920 → 0.942 on BoolQ,
  0.931 → 0.947 on RTE, 0.950 → 0.953 on FEVER; accuracy 0.856 → 0.872 on BoolQ and 0.856 → 0.877
  on RTE.
- The head and its temperatures were fitted on a pool about three times larger and broader than the
  one behind 1.3.0.
- `noul` answers more decisively: a clear case reads as a clear yes or no. Its calibration error is
  higher than in 1.3.0; `tfu`, `choice` and `scale` stay calibrated, and `typecastlm.calibrate`
  refits `noul` on your own rows.
- No change to the API or the package: the published package reads 1.4.0 as it is. The model is
  tagged `v1.4.0` on the Hub.

## 1.3.0 — 2026-09-30

- The model's head and calibration refit. `noul` and `tfu` now share one temperature, so `noul`
  is exactly the yes/no part of `tfu` and the two never disagree.
- This trades a little accuracy on BoolQ and RTE for calibration: the calibration error is lower on
  every public pool in the model card, and the third answer reads better.
- The model repository now tags its versions: `v1.2.2` and `v1.3.0`. `main` is the latest; to keep
  a version, pin it, e.g. `from_pretrained(…, revision="v1.2.2")`.

## 1.2.2 — 2026-09-29

- A small correction in how yes/no questions are read, and the model's calibration refit.

## 1.2.1 — 2026-09-27

The first version published as a wheel and an image; 1.2.0 was tagged and never uploaded.

- The image carries a C compiler. The linear-attention kernels are Triton, which builds a
  launcher stub with `cc` when a kernel first runs; without one the container loaded, answered
  `/health`, and failed its first question on a GPU. CPU checks could not see it.
- `TYPECASTLM_NO_FLA` runs the trunk without those kernels, to compare or to debug. In the
  container on a 16 GB card: 48 ms against 163 ms on 165 tokens, 682 ms against 1186 ms on 3500.
- A bundle on the GPU: six questions about a 3500-token state in 844 ms, against 682 ms for one.
- The image has an entrypoint, so flags follow its name: `docker run … typecastlm --backend jev`.
- Switching away from weights held here frees the card: 7.3 GB to 0.2 GB on the way to the Jev
  proxy, and back to the weights in ten seconds from the cache.
- One repository for the model in every form. The GGUF files and `head.json` live beside the
  safetensors weights in `mihailgribov/typecastlm-qwen3.5-3.8b`, and a tag picks the form the way
  `llama-server -hf` takes it: `…:Q8_0` and `…:BF16` are the GGUFs, no tag is the weights.
  `--model` and `TYPECASTLM_MODEL` take `repository[:tag]`; the service refuses a tagged name
  for weights held here, and for an embedding backend fetches the head and the wording from the
  same repository. `scripts/publish_gguf.py` uploads the files. `docs/MODELS.md` is the
  convention, with what a model on another base has to supply.
- `prompt.json` may carry `chat_frame`, the tokenizer's own rendering of the chat template, and
  the launcher's reader uses it; its cached copies of `prompt.json` and `head.json` are checked
  against the Hub by ETag, so a wording changed upstream is not read from a cache.
- The image runs under any `--user`: a user name is in its environment, where torch looks for one.

## 1.2.0 — 2026-09-27

The service grows into a deployment, and the rest of the Jev API arrives.

**Added**

- A Docker image and a compose file: `docker compose up -d --build` serves the API on a GPU host
  with the libraries pinned to the versions the numbers were measured with, and the weights in a
  volume that survives rebuilds. A second compose layer runs the same image on a CPU. The whole
  of it is in `docs/DOCKER.md`.
- `GET /v1/models`, behind the same key, listing the checkpoint and the alias
  `typecastlm-latest` in the shape that API gives a model.
- Every `typecastlm-serve` flag is also `TYPECASTLM_<FLAG>` in the environment; the container is
  configured that way and runs the command with no arguments.
- The model answers one request at a time and the rest wait, up to `--queue` of them (32); past
  that the service says `529` with `Retry-After`, which the client already retried on.
- `instructions` and criterion descriptions take a string, an object, an array or nothing, as
  the Jev API allows: an option without a description is read by its name alone. Until now an
  object was a `500` and a missing description a `TypeError`.
- A `422` for a question that cannot be asked now names it: `detail` is the list FastAPI gives a
  malformed body, with the question's key in `loc`, so a bundle of twenty is refused with the one
  that is wrong.
- `X-Request-Id` and `X-Process-Time-Ms` on every response; `/health` reports dtype, version and
  the queue's load.
- The contract as a schema: `typecastlm.schema` spells out every question and answer type,
  the errors and the bearer scheme, so `/openapi.json` and `/docs` describe the service the way
  the Jev schema describes Jev — until now they said `object`. The same file is committed as
  `docs/openapi.json` (`scripts/export_openapi.py`, and a test that it is current).
- The image is published: `ghcr.io/mihail-gribov/typecastlm`, tagged with the package version
  and `latest`. The compose file pulls it and keeps `--build` as the way to build the same thing
  here.

- The model under a launcher. The trunk converts to GGUF with the stock llama.cpp converter
  (`scripts/convert_gguf.py`), the head is written as `head.json` (`scripts/export_head.py`),
  and `EmbeddingReader` reads the model through a llama-server serving that GGUF as embeddings:
  the prompt from `prompt.json`, the vector from the server, 39 dot products, the mode's
  temperature. `Client(transport=EmbeddingReader(...))` is the same client with the same methods.
  Against transformers, bf16 stays within 0.006 in probability and Q8_0 within 0.014, every
  verdict the same; Ollama normalises its embeddings and is not a backend. The reader speaks
  llama-server's native route and the OpenAI-style `/v1/embeddings` (vLLM, TEI), refusing a
  server that normalises. `docs/LAUNCHERS.md`.
- The prompt and the reading of logits moved into `typecastlm.reading`, shared by the service's
  reader and the launcher's; `tests/same_reading.py` still agrees 4/4.
- The service chooses where the trunk runs: `--backend local` loads the weights, `--backend
  llama` or `openai` puts the same Jev API in front of an embedding server, with no torch in the
  process. `/health` names the backend. The full live suite passes on both paths.
- A bundle reads the state once. In the service and in the local reader the prompts' common
  token prefix runs once with a cache and the questions' tails are read as one batch continuing
  from it; the hybrid trunk's linear layers are continued from the cached state by a patch that
  transformers lacks (it restarts them past one token). Against the questions asked one by one:
  0.005 in probability on average, 0.02 at the 95th percentile (140 × 3, bf16); on a mixed
  bundle of six modes 0.017 at worst, and a bundle of six took half the time of six passes on a
  CPU. `usage.input_tokens` now counts the state once. Developed on a copy in
  `experiments/72_jev_quadrat`.
- The head through numpy when it is there (`typecastlm[embed]`, and the images): one matrix
  product a question instead of 3 ms of Python; without numpy the reading is unchanged.
- `docker-compose.llama.yml` and `.llama-cpu.yml`: llama.cpp's own server as a second container
  that fetches the GGUF by name and takes the GPU, ours in front of it; the embedder scheme in
  one command, with nothing of theirs built into our image. Checked on a CPU host: 27/27 through
  the two containers, and on a GPU.
- `--concurrency`: requests on the backend at once, 1 for weights held here and 8 for a
  llama-server or Jev, which queue for themselves; `/health` reports `running` and `slots`.
- Settings precedence: a flag or a variable given now wins, what `/admin` chose fills in the
  rest, then the defaults — so a compose overlay pins its backend and a plain `up` keeps the
  page's choice. The compose defaults are empty for that reason.
- The service as a proxy: `--backend jev` forwards to TypeSafe's Jev and answers in the same
  shape, translating `tfu` and `scale` levels; `logits` and `marks` are optional in the schema
  because a proxied answer has none.
- `/admin`: a page showing the three schemes — weights here, an embedding server, Jev proxied
  — drawn, with a form each, switching at runtime through `POST /admin/config`. The old backend
  answers until the new one is loaded, a failed switch leaves it in place, the settings that
  worked go to `--config` (in Docker, the `hf-cache` volume) and fill in, at the next start,
  whatever the flags and the environment leave unset. A service that cannot load its model still starts and answers 503 on `/v1`.
  Live: 16/16, including the switch Jev → llama-server → Jev.
- One client for every server that holds the model: `Client(endpoint, api=…)` with `typecastlm`,
  `jev`, `llama`, `openai` or `auto`, `host`/`port` as an alternative to the address, and
  `Client.jev()` for TypeSafe's Jev at its own address with `TYPESAFE_API_KEY`. Against Jev,
  `scale` levels travel as the list its API defines and come back under your names, `tfu` is
  asked as a `choice` with a third option and says `native=False`, and errors arrive as
  `ApiError` with the status and Jev's message. `models()` and `info()` say what is at the
  other end. Checked live against Jev: 7/7.

**Changed**

- The answer's `model` is the checkpoint's short name (`typecastlm-qwen3.5-3.8b`), never a
  filesystem path, whichever way the weights were loaded.
- `--api-key` takes several tokens separated by commas.
- `transformers>=5` in the `local` and `server` extras: the checkpoint's tokenizer is saved in
  its format and 4.x cannot load it. `jinja2` and `accelerate` are listed too, since transformers
  stopped pulling the first in and the second is what `device_map` wants.

**Fixed**

- On a CPU with `flash-linear-attention` installed the trunk called its Triton kernels and failed
  with `0 active drivers`. The service now hides the package when it is not on CUDA, and the same
  image serves both.

## 1.1.2

**Fixed**

- The service refused a `state` that was not a string. The API this follows takes a string, an
  object or an array, and a caller sending structured material got a 422 — on a public suite of
  231 decisions that was 35 of them. An object or an array is now rendered as JSON, which is what
  the readers were measured on.

**Added**

- `choice` and `score` answers carry `marks`: which letter or digit each option was given. The
  mark is the option's position, so renaming an option cannot move the answer but reordering can,
  and until now nothing over HTTP made that visible. Measured on a public suite: reordering the
  options of 213 questions flipped 29 verdicts. README and `docs/API.md` now say so, and
  normalising the per-letter bias does not fix it — the letter and the position are the same
  number, and subtracting it removes one flip in eighteen.

## 1.1.1

`NOTICE` only — no code changed. It still described the head as 29 rows, which it stopped being
when the checkpoint was repacked to carry all 26 letters; a statement of what a derivative changed
is the one file that has to be right. It now says 39 rows and 36 marks, and names where the
wording and the temperatures live.

## 1.1.0

`noul` was reading three logits where two decide the question, and the third at the wrong
temperature. It is now a softmax over the two criteria, which is what the mode means and what the
API it copies returns. The service, meanwhile, answered in a shape of its own; it now answers in
Jev's, field for field.

**Breaking**

- `Answer.unknown` and `Answer.p` are gone. `noul` answers over two criteria; the third answer is
  `tfu`, a mode with its own temperature. A verdict and an abstention are two readings of one pass
  and were never one number.
- `Reader.ask` is `Reader.noul` and `Reader.ask_many` is `Reader.noul_many`, so every mode carries
  the name the API uses. The old names still work.
- The service answers `POST /v1/systemone` with `{"type": ..., "noul"|"choice"|"score"|"tfu": ...,
  "probabilities", "confidence", "legend"}` instead of `{"kind", "logits"}`. `logits` is still
  there on every answer, beside those fields rather than instead of them. `/v1/typecast` still
  routes to the same handler.

**Added**

- `choice` takes up to 26 options, where it took 16. A mark is read by the model's own output row
  for that token, which is what the head caches, so a mark the head lacks is still readable: the
  reader and the service take the row from the embedding and get the same number to the last bit.
  The checkpoint was repacked to carry all 26 letters as well, which is what the plain
  `text-classification` pipeline reads, and split into shards so that the next change to the head
  costs the 195 KB it weighs rather than 7.5 GB.
- `score` accepts an ordered list of levels, the form the Jev API documents; a map still works and
  then its keys are what comes back.
- `usage.output_tokens`, always 0 — nothing is generated.
- `Choice.score` on a `scale` answer: the mean level, which the service was already returning and
  the client dropped.
- `tests/live_service.py` — the client against a running service: four modes, a bundle, the
  refusals and the key. Not part of `pytest`, because it needs weights.

**Fixed**

- `TYPECASTLM_ENDPOINT=http://localhost:8000` — the address anyone writes after starting the
  service — posted to the bare host and got a 404: the client never added the route. A host
  without a path now gets `/v1/systemone`; an endpoint that carries a path of its own is left
  alone, since a gateway may mount the service anywhere.
- The marks mode read the wrong row and asked the wrong question. A mark appears as `" A"` and as
  `"A"`, and the reading takes the stronger of the two — which is what the temperatures were
  fitted with, and what the head could not express, since it carries one row per mark. The
  wording drifted too: the service and the reader asked a rubric with named levels two different
  questions, and neither was the one the numbers were measured with.
- The wording of the marks mode now travels with the weights, under `marks` in `prompt.json`,
  where the two-criteria wording already was. `tests/same_reading.py` compares the prompt the
  reader builds with the prompt the service builds, character by character.
- The client never honoured `Retry-After`: the value was read into a variable that had just been
  set to `None`, so a service asking for a longer pause got the doubling instead.
- The connection pool was mounted for `https://` only, so a local service — which is the usual
  one, since there is no hosted endpoint — fell back to the default pool.
- `--api-key` on the service: a bearer token, and 401 without it. Validation failures answer 422.
- `docs/API.md` — the whole HTTP contract, laid out the way the reference it follows is, and a
  section naming every difference a caller moving from Jev would meet.
- `scripts/sync_model.py --check` proves that the reader shipped beside the weights is this
  package's own, and `scripts/publish_hf.py` pushes the model repository from the clone next to
  this one. `docs/RELEASING.md` says where each repository lives and what goes into it.

## 1.0.0

The first release, and a major one because the interface is now whole: all four question types are
implemented, so there is nothing left that a caller would have to work around. What this version
promises to keep:

- the question types `noul`, `tfu`, `choice` and `score`, and the shape of what they return;
- the contract with a checkpoint — the first three head outputs are `true`, `false`, `unsure` in
  that order, and answer marks follow as `mark_*`;
- a temperature per mode in `prompt.json`, applied client-side.

Breaking any of those would be 2.0.0.

- **Three modes.** `choice` (two to sixteen options) and `scale` (an ordinal rubric) join `noul`
  and `tfu`. They are not approximations: the checkpoint carries a head row per answer mark, so a
  choice costs the same one pass as a verdict.
- **New checkpoint**: `mihailgribov/typecastlm-qwen3.5-3.8b` — Qwen3.5-4B cut at block 27, a head
  of 29 rows (three answers and 26 marks).
- **A temperature per mode**, shipped with the weights and applied client-side.
- **Per-answer shifts removed.** The third row of the head is now a direction computed from data
  and scaled to the other two; the offset the shifts corrected went with the old construction.
  Fitting them on top now buys 0.005 of calibration error and no accuracy.
- `calibrate()` fits one temperature by minimising calibration error, not cross-entropy — the
  latter chose 5.63 where 2.85 is right, and made the error larger.

## 0.1.0

First release. A client for the decision service, and only that.

* `Client.noul` — one closed question about one document, answered with a probability, its
  log-odds, and the weight of "nothing here decides it".
* `Client.ask` — the same in the service's request body, one question at a time.
* `typecastlm` command — one question over a file of documents, JSON lines in and out.
* One dependency: `requests`.

Refused on purpose rather than approximated: question types `choice` and `score`, and bundles of
more than one question. Both will arrive measured or not at all.
