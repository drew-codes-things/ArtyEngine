# The engine's HTTP API

| Endpoint | In the engine |
|---|---|
| `GET /`, `HEAD /` | Answers that the engine is running |
| `GET /api/version` | The engine's own version; `carries_on` is true when it knows [`carry_on`](#answers-that-carry-on) |
| `GET /api/tags` | Every model in the store and in `model_roots`, minus `internal_models`, then the `remote/` models of `remote_models` |
| `GET /api/ps` | Loaded models, their context and VRAM, and the runtime each one runs on: `runtime` (`default`, or the name `named_runtimes` gives it) and `runtime_release` (the release folder it was installed into, or `external`); `context_origin` (`request`, `setting`, `model`, `auto` or `default`), `context_free_mb`, `context_placement` and `context_note` say how `context_length` (the context of one chat) was chosen; `slots` and `slots_note` say how many requests it answers at once ([configuration.md](configuration.md#automatic-context-size)); `split_note` says when and why a model is split by layers against its `split_mode`, `expert_cache_note` when it runs without its `expert_cache_mb` ([configuration.md](configuration.md#how-a-model-is-split-over-cards)); `processor` holds the thread counts, the processor library and why ([configuration.md](configuration.md#models-on-the-processor)) |
| `POST /api/show` | Details, parameters, template, capabilities, model info, and `runnable` |
| `POST /api/chat` | Streamed or not; tools; `think` (true, false, unset, a level); `format` (`"json"`, a schema); images; `keep_alive`; sampling; `num_ctx`; `num_gpu`; `truncate` ([below](#chats-longer-than-the-context)); `_debug_render_only` |
| `POST /api/generate` | Prompts, streamed and not; an empty prompt loads a model, and with `keep_alive: 0` unloads it (with `api_keys` set, only for a key with `manage`); `raw` prompts, with a `format` too; `suffix` fills in the middle |
| `POST /api/embed`, `POST /api/embeddings` | Embeddings |
| `POST /api/pull` | Hugging Face names (`hf.co/<owner>/<repo>:<quant>`), served under a short name read from the file, and the short names in the config's `short_names_file`, or a short name with its own `source`, with progress; one pull at a time (more below) |
| `POST /api/formats` | Which quantisation of a model suits this machine; downloads and changes nothing ([below](#which-file-to-pull)) |
| `POST /api/suggest` | Which of the models the engine knows suits this machine; downloads and changes nothing ([below](#which-model-to-run)) |
| `POST /api/rename` | A new name or label for a model in the engine's own store; the old name keeps answering ([below](#model-names)) |
| `POST /api/create` | A model made from an installed model, a sent blob or sent files, with a recipe ([below](#making-models)) |
| `POST /api/copy` | A second name for a model |
| `HEAD /api/blobs/sha256:<hex>`, `POST /api/blobs/sha256:<hex>` | Whether the store has a blob (200 or 404); send one with a `Content-Length` or chunked (201 when new, 200 when already there; 507 when it would leave less than `pull_keep_free_mb` free) |
| `DELETE /api/delete` | Models in the engine's own store. Models read in place from `model_roots` answer 405, internal models and deletes during a pull answer 409 |
| `GET /api/workers`, `GET /api/status` | RPC workers and their health; the engine's state in one answer, where each loaded model also carries `runtime` and `runtime_release` as in `/api/ps` ([rpc.md](rpc.md)), `hardware` sums up the memory, the graphics device and the backend with its reason ([configuration.md](configuration.md#choosing-a-gpu-backend)), `cards` lists every graphics card with its id, name and memory ([choosing a card](configuration.md#choosing-a-card-for-each-model)), `model_cards` the models with a card setting and who set it (left out for a key without `manage`), and `processor` says what the engine read about the processor and the threads it picks, `load_times` and `main_model` are described in [configuration.md](configuration.md#load-modes-and-load-times), `guess_ahead` in [guessing ahead](configuration.md#guessing-ahead) (also in `/api/ps`), `saved_prompts` in [the fixed prompt on disk](configuration.md#the-fixed-prompt-on-disk), `tuning` in [tuning a model](configuration.md#tuning-a-model-for-this-machine), and `vram_budget_mb` is the budget that counts, beside `vram_budget_lowered_from_mb` when a Mac [lowers it](macos.md#memory-on-apple-silicon). `GET /api/status?gpu=true` adds `gpus` ([below](#gpu-readings)) |
| `GET /api/gpu-layout` | The graphics cards and a suggested card, or split, for each installed model; loads and changes nothing ([how](configuration.md#choosing-a-card-for-each-model)) |
| `GET /api/model-cards`, `POST /api/model-cards` | The card each installed model is set to, who set it, whether it fits and a suggestion; choose another one ([below](#the-card-of-a-model)) |
| `GET /api/logs` | The engine's own log or, with `?model=<name>`, one model's runtime log; `follow=true` keeps sending new lines ([below](#logs)). Only from the engine's own machine, or with a key that may manage (403) |
| `GET /api/extra-runtimes`, `POST /api/extra-runtimes` | The extra runtimes, what they need and whether this machine can run them; check again, install or pick one ([below](#extra-runtimes)) |
| `POST /api/load-test` | `{"model": "<model>"}`: times the model's load modes and remembers the fastest ([how](configuration.md#load-modes-and-load-times)). Unloads idle models, so only a request from the engine's own machine that no proxy passed on is served (403, [limits](security.md#the-load-test)); 409 when there is nothing to time or a model is busy |
| `POST /api/guess-test` | `{"model": "<model>"}`: measures whether guessing ahead helps the model ([how](configuration.md#guessing-ahead)). `types` may list the types to compare, such as `["ngram-mod", "draft-mtp"]`; anything but a list of names answers 400. `"draft": "<small model>"` measures a pair, which is used from then on when it wins ([how](configuration.md#a-small-model-that-guesses-for-a-big-one)); 404 when it is not installed, 400 when it is a remote one. `"thinking": true` times thinking as a kind of text of its own also when no drafter is compared. Served like the load test: only to the engine's own machine (403), and 409 when there is nothing to measure or a model is busy |
| `POST /api/tune` | `{"model": "<model>", "try_seconds": 180, "total_seconds": 1200}`: tries launch settings for the model and saves the fastest for this machine ([how](configuration.md#tuning-a-model-for-this-machine)). Answers when it is done, with `winner`, `why`, `tries`, `skipped` (what was not tried and why, such as `expert_cache` on a runtime [without an option for it](configuration.md#often-used-experts-on-the-card)), `interrupted`, `recorded` and `result_file`. Unloads idle models, so the same limits as for the load test hold (403); 409 when the model cannot be tuned or a model is busy |
| `GET /v1/models`, `GET /v1/models/<name>` | The models, the OpenAI way |
| `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/embeddings` | Passed to the model's runtime with the model's own parameters as defaults; streamed as server-sent events; remote models answer chats |
| `POST /v1/rerank`, `POST /rerank` | Reranking with a reranking model (pooling type rank) |
| `POST /tokenize`, `/detokenize`, `/apply-template`, `/infill` | The runtime's own tools, for the model named in `model` |
| `GET /props`, `GET /slots`, `POST /slots/<n>?action=save\|restore\|erase`, `GET`/`POST /lora-adapters` | The runtime's state for a model named by `?model=` or the body; when exactly one model is loaded it may be left out. Reading these never changes a loaded model's keep-alive; `/props` leaves out the build and the model's path. A slot `filename` is a plain name (letters, digits, `.`, `-`, `_`, at most 100) and each model keeps at most 64 slot files (to make room, overwrite a name already used or remove old files from the model's folder under `state_dir`/slots); the engine's own `_fixed-` files there are not counted and cannot be named. Slots and their files are shared by all callers, so with `api_keys` set the three actions need a key with `manage`, and a key without it reads only [listed fields](security.md#what-a-key-without-manage-can-do-to-others) |
| `GET /metrics` | Prometheus text: every loaded runtime's metrics, named `arty_runtime_<name>` with a `model` label and the engine's own help text, plus the engine's own (`arty_engine_loaded_models`, `arty_engine_rpc_worker_up`) |
| `GET /health` | `{"status": "ok"}` |
| `POST /api/push` | **501**: there is no registry to push to |
| `POST /api/generate` raw with images, or with a `template` | **501** |
| Models whose file keeps the vision weights inside it (such as `qwen2.5vl:7b`) | Listed, but chats answer **501**: not supported, pull a build with a separate projector file instead |
| Split GGUF files on Hugging Face | Refused by `/api/pull` |
| Anything else | 404 |

Errors on the `/v1` routes have the OpenAI shape, `{"error": {"message", "type", "code"}}`; the others keep `{"error":
"<message>"}`. An error of the runtime or a remote server can hold paths, addresses, keys and pieces of the chat, whether it
comes with an error status, inside a 200 answer or in the middle of a stream. So on every route a client gets plain words
with the kind and the code of the error, such as `the model failed to answer, and the engine's log says more (server_error,
code 500)`. The engine's own log gets the cause, with keys hidden and quoted text cut out. Two sorts of errors say more:

- A prompt that is too long, whatever words it was refused with, is always told as `the request exceeds the available context
  size (exceed_context_size_error, code 400)`, with the token counts of the request and the context when the runtime told
  them. Its `type` in the OpenAI shape is `exceed_context_size_error`, and the status is 400 when nothing was sent yet; only
  an answer passed through as it is keeps its 200.
- A few fixed wordings that programs look for stay, without what stands around them: `failed to parse grammar`, `failed to
  initialize samplers`, `error parsing tool call`, `not found`, that tools, pictures or another ability are not supported, and
  that the models of another engine are busy.

An error status of the runtime stays the status of the answer (500 for one above 500, except 501), one of a remote
server becomes a 502, or a 404, 429 or 503 when that is what it says. Inside a 200 answer a code from 400 to 499, or
501, is the status when nothing was sent yet; any other error is a 500, one of a remote server a 502. An answer passed
through as it is (`/completion`, `/v1/responses`, `/v1/messages`) keeps its shape: the error keeps `type` and `code`,
and of the fields beside it only the known fields of an answer and plain numbers stay. The generated text is never
changed. A stream passed through as it is ends the way the runtime ends it (`[DONE]`, `"stop": true`, `message_stop`,
`response.completed`); when the runtime stops before that, the engine adds an `event: error` with a `{"type": "error",
"error": {...}}` body, and when it closed before sending anything the request is asked again on a fresh runner.
[parity.md](parity.md) lists what the engine covers of the common local-model protocols.

The engine reads each line of a passed-through stream whole, up to 8 MB a line; a longer line is passed on but not read.
An error event, `data:` with or without the space, is held back until its newline so it can be rewritten whole. The
whole `"error"` token has to be inside the first read of the line (the first 64 KB), and only a top-level `error` member
with the fields beside it, the one of a `response` or of one of the `choices`, and the words of an event of the type
`error` are rewritten. Any held line that is cut off in the middle of its JSON, meaning any `data:` line with `"error"`
in its first read and not only an error event, is replaced by such an error, and the stream then gets an `event: error`
anyway. An error line over 8 MB is passed on as it is. Two more by-design edges follow from the 8 MB limit: a stream cut
right after a complete line over 8 MB gets no `event: error`, because that line may have been the end; and a real end
over 8 MB that is followed by anything else, such as a keepalive, or that arrives without its newline, gets a false
`event: error`.

With `api_keys` in the config, a request without a valid key answers 401, one the key may not make 403, and one over the
key's limits 429 ([configuration.md](configuration.md#api-keys)).

Every answer carries `Server: arty-engine/<version>`.

## What a model can do

With `capability_records` on in `engine.json` (off by default), every local model in `/api/tags`, `/v1/models`, `/api/ps`,
`/api/show` and the `loaded` list of `/api/status` carries a `capability_record`, read from its model file, its projector
file and the chat template the engine uses for it:

| Field | Meaning |
|---|---|
| `type` | `dense` or `mixture-of-experts` |
| `vision` | It reads pictures. A projector that only handles sound does not count |
| `tools`, `thinking` | Its chat template takes tools; its chat template has a thinking part |
| `embedding`, `reranker` | It answers `/api/embed` or `/v1/rerank` instead of chats |
| `speech` | It is a speech model, or its projector handles sound |
| `context_length` | The longest context it was made for, `null` when the file does not say |
| `quantization` | The format of its weights, `null` when the file does not say |
| `chat_template` | Whether the engine has a chat template for it |
| `prediction_layers` | How many extra layers that predict further tokens the file carries, `0` for none ([what they are for](configuration.md#guessing-ahead)) |

The engine then answers 400, before loading anything, to a request the model cannot serve: pictures, sound or tools to
a model without them, text requests to an embedding, reranking or speech model, and embeddings from a reranking model.
Only what the files rule out is refused. Tools with `tool_choice` `none` pass, and so does a request about which the files
say nothing the engine can use: no chat template in the model file, or only one stored beside it that no installed model
shares, and a projector that can't be read or doesn't say what it handles. Such a request is answered as with the setting off.
This covers the `/api` and `/v1` routes, `/completion`, `/infill` and `/apply-template`. Remote models have no record and
are not checked. A projector or chat template given through `extra_args` is not read either, so leave the setting off when
a model gets one that way.

`tools/model_matrix.py` is the check to run before a release. It asks a running engine for a short answer of every kind
each installed model can give, checks that pictures and tools it cannot take are refused, prints one line per model and
exits 1 when any model fails. It reads `capability_records` from the same settings file as the engine and works with it on or
off. What the files leave open is marked `not checked`, and so is, with the setting off, what the engine then judges
differently from the record, such as pictures to a model whose projector only handles sound. It loads every model in turn:

```bash
python3 tools/model_matrix.py matrix.json --config /srv/ai/arty-engine/engine.json
```

A speech model is marked `not checked`, because the engine has no speech route.

## GPU readings

`GET /api/status?gpu=true` adds `gpus`, one entry per card: `index`, `name`, `total_mb`, `used_mb`, `free_mb`,
`utilization_percent`, `temperature_c`, `power_watts` and `source`. A reading the card or its driver does not give is
`null`, and the list is empty on the `cpu` backend or when no card can be read. The cards are asked at that moment, with
`nvidia-smi` or the amdgpu driver's own files, so without `gpu=true` the status is as quick as before. On an AMD
card the utilization, temperature and power are untested; where the driver's files are missing only the memory is shown.

## Logs

`GET /api/logs` answers `{"model": null, "lines": [...]}` with the newest lines of the engine's own log since it started,
of which it keeps at most 5,000 lines and 2 MB.
`?model=<name>` gives the log of that model's runtime instead, which also holds earlier loads; it is empty for a model
that was never loaded. `lines` is how many (200 unless given, 0 to 5000; a model's log is read back at most 1 MB).

With `follow=true` the answer is a stream of `{"line": "..."}` objects, one per line: first the newest `lines`, then every new
one as it is written, until the client closes it or the engine stops. An empty line is sent when nothing was written for 15 s.
At most 8 requests follow at once (429).

A line longer than 2,000 characters is cut. A control character or a line end other than a newline is written out, such as `\r`
or `\u2028`, so the output of a runtime can not pass for a line of the engine.

What follows a `?` in a path or link, the value of a header, a cookie and what follows a prompt or message field is left out and shows as `(hidden)`. The lines after a prompt show as `(hidden)` too,
until the runtime or the engine writes a line of its own. When the loader prints a model's chat template or a token, only
the rest of that line is hidden, so the reason a load failed stays readable. So do keys, passwords, tokens, logins in links
and every run of 20 or more letters, digits and `-_./+=`, which takes long file paths and model names with it. This goes
by how such text is usually written, so an unusual form can still get through, and a log can hold other private details. It
is therefore only served to a request from the engine's own machine, under a localhost address, that no proxy passed on. With
[`api_keys`](configuration.md#api-keys) set, a key with `manage` is needed instead, and gets it from anywhere.

## Marking the fixed prompt

`fixed_prompt` is an optional field of `POST /api/chat` and `POST /v1/chat/completions`. It says which part of the request
is fixed setup, so that the engine may keep it [on disk](configuration.md#the-fixed-prompt-on-disk) when the owner has
switched that on for the model. It is an object with one of two counts:

- `{"messages": 2}`: the first 2 messages are fixed;
- `{"characters": 5200}`: the first 5,200 characters (Unicode code points) of the first message are fixed, and what
  follows in it is not.

Add `"tools": true` when the request's `tools` are fixed too: the same ones in the same order each time. Without it they
are never saved. It stands beside one of the two counts, not alone.

```json
{"model": "qwen3:14b", "fixed_prompt": {"messages": 1},
 "messages": [{"role": "system", "content": "You are the house assistant. ..."}, {"role": "user", "content": "Hello"}]}
```

Marked messages must be the `system` or `developer` messages the chat starts with, with a string as content. A mark on
any other role, or one that covers more than there is, such as the tools of a request without any, answers 400. The answer to a request does not depend on the mark,
and the mark is not passed on to the runtime or to a remote server. Other routes do not read it. What a caller promises
with it is in [security.md](security.md#the-fixed-prompt-on-disk).

## Priority and waiting

Chat, generate, completion, infill, embedding, rerank, `/v1/responses` and `/v1/messages` requests may carry
`"priority": "voice"`, `"chat"` or `"background"`; without it a request is `chat`. A `voice` from a caller that
[may not claim it](configuration.md#slots-the-queue-and-priority) counts as `background`. Any other value answers 400.
The engine takes the field out before the runtime sees the request. A request waits in the engine while the model's slots
are busy ([order and limits](configuration.md#slots-the-queue-and-priority)); it answers 429 with a `Retry-After` header
when too many are waiting and 503 when the engine stops while it waits. A client that closes its connection leaves the
queue at once. One that only closes its sending side keeps its place; to tell the two apart, the engine sends an
HTTP/1.1 client that did so one `100 Continue` while it waits, which HTTP clients skip, and an HTTP/1.0 client the
first word of its answer, `HTTP/1.1`, ahead of the rest.
Requests that take no slot (loading a model, `/tokenize`, `/detokenize`, `/apply-template`,
`/v1/messages/count_tokens`, `/props`, `/slots`) don't wait here, and neither do chats to remote models.

With `stop_background_for_urgent`, a stopped background answer says so, and the caller can ask again:

- A streamed `/api/chat` or `/api/generate` answer ends with `"done": true` and `"done_reason": "preempted"`.
- A streamed `/v1/chat/completions` or `/v1/completions` answer ends with `"finish_reason": "preempted"`, then
  `[DONE]`. A streamed `/infill` ends with `"stop": true` and `"stop_type": "preempted"`.
- A streamed `/completion`, `/v1/responses` or `/v1/messages` answer ends with an `event: error` whose message starts
  with `preempted`.
- An answer that is not streamed is a 503 whose error message starts with `preempted`; no part of it is delivered.

### Answers that carry on

A `background` request to `/api/chat`, `/api/generate` or `/v1/chat/completions` may add `"carry_on": true`. It then is a
[guest](configuration.md#guests): any other request that needs its slot stops it, and the answer goes on by itself from
the text it had. The caller gets one whole answer, streamed or not. `max_tokens` and `num_predict` count over the whole
answer, and so does the usage. Without `"priority": "background"` the field has no effect. With `n` above 1, `logprobs`,
a `raw` prompt or on another route it answers 400.

- While a streamed answer waits, `/api/chat` and `/api/generate` send a line without text and with `"paused": true` at
  once and every 10 seconds, then one with `"paused": false`. `/v1/chat/completions` sends the comments `: waiting` and
  `: going on`, which clients skip. An answer that isn't streamed just takes longer.
- Tool calls are streamed whole. A half-written call is written again from its beginning.
- Some answers can't go on from the middle: those with a `response_format`, a required tool call, pictures or
  fields the engine doesn't know, and those of models that mark their thinking or tool calls in another way than
  `<think>` and `<tool_call>`. The engine begins them again. To keep words from arriving twice, such an answer is
  streamed only once it is complete.
- When the answer has waited `carry_on_wait_seconds` in all, or the engine stops, it ends with a 503, or with an
  error in the stream if that has begun.

`guests` in `/api/status` has `door` (`state` is `off`, `open` or `closed`, then with `why`; and the number of `requests`
inside) and `answers`, one entry per guest: `state` (`running`, `waiting` or `stopped`), `model`, `seconds` since it was
asked, `waited_seconds`, how many `stops` it had and how often it was `begun_again`. It never holds any text.

`/api/status` has `queue`: `running` and `waiting` counted by kind, `longest_wait_seconds` and `queue_limit`, with
nothing from the requests themselves.

## Models the engine cannot read

A model the engine can't read or describe is left out of `/api/tags`, and a loaded one it can't describe out of
`/api/ps`, with a warning that names it, so one bad file never takes the lists away from the other models; the chat
and show of a model it can't read answer `couldn't read <name>: ...`. A model
file's header is read within limits far above any real model: 65,536 keys, 64 KiB for a key or a tensor name, 64 MiB
for one text value and 128 MiB of text in all (keys, tensor names, text values and the text in short arrays; the long
token and merge lists are stepped over and not counted, so a large vocabulary reads), 8 dimensions for a tensor, arrays
nested at most 8 deep, and a million values and tensors in all. Tensor names are read but not kept. A file the reader
refuses is not read again until it is replaced or its size or change time changes. A header count of the wrong type
(such as a context length written as text) or a float too large for a 64-bit whole number counts as unknown, and a
number JSON can't hold (not a number, infinity) and a long list inside a short one are shown as `null` in
`model_info`.

## Thinking that leaks into the answer

Thinking that leaks into the answer: some models (first seen with `mimo-v2.6:9b`, since retired) write their reasoning and a closing
`</think>` into the reply even with `think` false. Whether a model can leak is decided once when it loads: a thinking
model can when it is named in `thinking_leakers` or its chat template does not read `enable_thinking`. `mimo-v2.6:9b`
needed naming: its template read the switch, yet the model still wrote its reasoning into the answer. Any other
model (such as `qwen3:14b`) streams its content at once and exactly as written, think tags included. For a model that
can leak, chat and generate replies (not raw ones) are read the same way streamed and not streamed, so both give the
same answer. Until the first closing tag, reasoning from the model or the end of the reply, content is held back, so a
streamed reply without a closing tag arrives in one piece at the end, however long it is. The text before the first
closing tag goes into `thinking`, or is dropped when the request has `think` false, and the answer starts after it,
without the blank lines that follow the tag. After that, a `<think>` ... `</think>` block in the answer is a second
block of reasoning and goes into `thinking` too, a lone closing tag is taken out, and both are logged as a warning; an
opening tag there that is never closed stays in the answer as written, unless the reply was cut by the length limit,
when the text after it is thinking. The same characters mean both things, so an answer from such a model that writes
the tags itself keeps only what follows the first closing tag, without any later tagged block. A reply with no closing
tag at all is delivered exactly as written, unless it was cut by the length limit after an opening tag: then the text
after the tag is thinking, the words before it (if any) are the answer, and a reply with words before the tag is
logged as a warning. A reply cut by the length limit before any tag can't be told from a cut answer, so it is
delivered as written and logged as a warning, since it may be reasoning. Once the model's runner has delivered
reasoning of its own, a model that is held only because its template does not read `enable_thinking` has its answer
passed on exactly as written; one named in `thinking_leakers` still has tagged blocks taken out of the answer. A name
in `thinking_leakers` that matches no installed model is logged as a warning at start. A reply from which the engine
moved text to `thinking` while the runner gave no reasoning of its own is logged at the normal level as `leak caught:`
with the model's name, each rule that moved text (text before the first closing tag, a tagged block in the answer, or
text after an opening tag in a reply cut by the length limit) with how many times it moved text and how many
characters of reasoning it moved (tags and surrounding blank space not counted), and the number of that model's
replies with a caught leak since the engine started. It is logged before the reply's last line is sent, and also when
the reader hangs up or the runner fails after the move. Tagged blocks taken out after the runner's own reasoning are
not counted (they are logged as late tags). The count is of replies the engine edited, not of proven leaks: an answer
of a held model that writes the tags itself, with no reasoning from the runner, cannot be told apart from a leak and
is counted too, so among the leaks the engine can see, the count is an upper bound. A tag with no reasoning in front
of it moves nothing and is not counted. Two kinds of leak are outside the count: a reply cut by the length limit
before any tag, which has its own warning, and a stream that ends with no finish reason and no tag, which is
delivered as it stands with no line; to judge a model, read `leak caught` together with the tagless-cut warnings. The
count starts again at 0 when the engine restarts.

## Pulls

Pulls: a short name already in the store is not downloaded again; one the engine can't run or read answers 409
(delete it, then pull). Each short name is pinned to the sha256 of its files, so a file changed on Hugging Face is
refused (502), and a short name that pins no projector takes none. A file listed without a size is refused (502).
Pulled manifests record the repo and revision. Any other name answers 400 with the form to use. With
`"stream": false` a pull that would break `pull_keep_free_mb` answers 507; a streamed pull reports that and a pin
mismatch inside the stream.

A pull can also name its own source: `{"model": "qwen2.5vl:7b", "source": "hf.co/<owner>/<repo>:Q4_K_M"}` fetches that
repository and quant and installs it under the short name given, and the manifest records the source. Without `source`
the short names in the config's `short_names_file` decide, as above. Pulling a name already installed from the same
source downloads nothing; `hf.co` and `huggingface.co` are the same host, and the owner, repository and quant are
compared without regard to case. From a different source the new files are downloaded and checked first, and only then
does the new manifest replace the old one, and the old copy is unloaded. A replace keeps only the new weights: the old
copy's template, system prompt and parameters are not carried over (the status line names the ones dropped), and the
old copy's files stay in the store, since a migration backup or a model left out with `--skip` may still need them.
The status line says how much space they hold (their model, settings and config files) and prints the cleanup command
in full, with the store's path and the engine's address; it runs only with the engine stopped, and it removes every
blob no model names, not only the old copy's, so run it without `--remove` first to see the list. Until then the old
files count against `pull_keep_free_mb`, so a second replace of a large model may answer 507. Like any pull that
writes a manifest, a replace means a migration made before it can no longer be undone. A new source whose files are
the old copy's is not a replace: only the recorded source changes, nothing is unloaded, and the loaded copy keeps
answering (the recorded source is not part of what decides whether a loaded model can be reused), and `/api/ps` shows
the new digest at once. A name installed only in another store root gets its new copy in the engine's own store and
the other root's copy is left as it is, no longer used. Every pull that names a source is logged as a warning with the
caller's address, the name and the source, and every replace with the old and the new source; `/api/show` shows a
model's recorded source (`name` and `revision`) when it has one. Projector rules, size checks and `pull_keep_free_mb`
apply as for any pull, and a source that matches a short name's catalogue entry, in any of the spellings above, keeps
its sha256 pins. `source` must be a Hugging Face name (400 otherwise), only a short name or that same Hugging Face
name can take it (400), and an internal model's name answers 409.

## Which file to pull

`POST /api/formats` with `{"model": "hf.co/<owner>/<repo>", "num_ctx": 8192}`, or `python3 -m arty_engine formats
<model> [--ctx N] [--cpu] [--json]`, reads the repository's file list from Hugging Face and says which GGUF suits this
machine. `model` may also be a short name or an installed model. `num_gpu: 0` (`--cpu`) answers for the processor, as
does a machine without a card. Nothing is downloaded, loaded or changed. One file list is read at a time (409 for another meanwhile), and one over
16 MiB is refused, here and for a pull.

The answer holds `recommended`, `why`, `smaller`, `better`, every model file in `files` (with `recommendable` and
`not_recommended_because`), `machine`, `device`, `context_length` and `notes`. `pull` is the name to hand to
`/api/pull`; `recommended` is `null` when nothing suits.

- A format the engine does not know, a split file (the engine cannot pull those yet) and a file another file's pull
  name would hide are listed but never recommended.
- A helper file beside the model (a draft model and the like) is listed but never recommended: a file holding less than
  half as many weights as the largest one, going by its size and format, or else one whose name marks it as a helper
  while other files' names do not. A format of fewer than 4 bits per weight counts as 4 when it sets what the largest
  one holds and the names do not tell two models apart, because small models keep much of a low-bit file at higher
  precision. A pull passes over a file with a helper name when another file matches the quant. Projectors (`mmproj`) are
  not listed; their memory is counted.
- When a file of a format the engine does not know, or one that misses a part, seems to hold more than twice as many
  weights as every file it can judge, it looks like the model. Then only files named like it or like the repository can
  be recommended; the format and packaging words such as `UD`, `imat` and `i1` do not count as part of a name.
- A file the list gives no size for, or a size that is not between 1 byte and 1 TiB, is never recommended. It
  is not compared by size: when its format is known and no other file looks like the model, it counts as the model by
  the same naming rule.
- `MXFP4` and `NVFP4` work on every card. They get the FP4 speed-up only when every NVIDIA card in the machine has
  compute capability 12.x and the runtime is a pinned build for CUDA 12.8 or newer; elsewhere they run without it, the
  `speed` words say so, and they are chosen by quality and size like any other format. The ternary formats `TQ1_0` and `TQ2_0` have no CUDA or
  ROCm kernel and are not recommended for those cards.
- On the card, the file with the best quality that fits wins, and a file within 0.01 perplexity of it that is smaller
  is preferred. If no file fits wholly, one that fits with part in processor memory is named, and says so.
  The same happens when the file that would be picked has a measured large quality loss and one that fits partly has a
  measured loss that is not large. A recommended file with a measured large loss comes with a warning in `why`.
  A format of fewer than 2 bits per weight, or `IQ2_XXS`, `IQ2_XS` or `IQ2_S`, also gives way to a file of 3.5 bits or more that fits partly; when none
  does, `why` warns that its answers will be much worse.
- On the processor, formats with a reordered or matrix kernel for its instructions (AVX2, AVX-512, AMX, ARM dot
  product) come first, unless their quality cost is large.
- Quality costs are the figures the runtime's own quantisation tool lists, mostly for Llama-3-8B; formats it gives no
  figure for say "not measured". They are not measurements of this model. A format without a figure is ranked by its
  bits per weight between the measured ones, and is never called the best quality.
- Speeds read "expected" unless `bench_report` names a result of `bench/bench.py` run on this machine that holds an
  installed file of this model ([configuration.md](configuration.md)).
- Free memory is what is free now, counting idle loaded models as free. The memory the context takes is counted only
  when some file of the model is installed, because it depends on the model's shape; otherwise `notes` says it is not.

## Which model to run

`POST /api/suggest` (`num_ctx` and `num_gpu: 0` as for `/api/formats`) ranks the chat models the engine knows, the
installed ones and those in `short_names_file`, that fit this machine. It asks no other server, and nothing is downloaded,
loaded or changed.

The answer holds `suggested` (`null` when nothing fits), `why`, `models` (all that fit, best first), `left_out` (the others,
each with `why`), `usable_mb`, `weak_machine`, `device`, `device_kind`, `backend`, `advice` and `notes`. Each model has
`installed`, `pull` (the name for `/api/pull`), `size_mb`, `read_per_token_mb`, `memory_needed_mb`, `fits`, `sparse`,
`size_unknown`, `checks`, `measured_tokens_per_second`, `estimated` and `why`;
a restricted one also has `"restricted": true`, installed or not.

- A model must fit with its context, after the same safety margin and `load_overhead_mb` a load leaves. A sparse model (a
  mixture of experts) may keep its experts in RAM; a dense one must fit wholly. An integrated chip is given half of the
  available RAM besides the memory set aside for it, except on Apple Silicon, where the [card's share](macos.md#memory-on-apple-silicon)
  is all there is.
- Expected quality is the parameter count divided by one plus the quality cost of the quant ([above](#which-file-to-pull)),
  so a 1 or 2 bit file ranks far below a Q4 one. A lower quant is left out when a better one of the same model fits,
  and one that keeps its experts in RAM when a copy without a large quality cost fits wholly.
  Two files are the same model when their names agree in all but owner, separators and quant; an installed file without a
  recorded source goes by the name in the file, or else by its architecture and parameter count.
- On a roomy machine the best expected quality comes first. Models within 3% of the best of them count as equal: there one
  that fits wholly comes first, then the one that reads less for each token. On a weak one (the
  processor, an integrated chip, or a card with less than 4096 MiB usable) the fastest of the larger models comes first.
- The fewer MiB a model reads for each token, the faster it is taken to be. A sparse model reads only the experts it uses,
  so it counts as faster than a dense model of its size.
  This is an estimate; a speed from `bench_report` is shown, not ranked by.
- Models with less than half the expected quality of the best one that fits come after the others. On a weak machine one
  that passes the checks is exempt, so the fastest model that passes them comes first.
- The checks are the `code` part of the `bench_report`: passed means at least half of the cases. A model that failed them is
  left out; one that was never checked comes after those that passed.
- A model that is not installed is sized from its name (`3B`, `30B-A3B`, the quant) with a typical context cache, and says
  `estimated`. A vision projector it would bring is not counted. One whose name gives no size is left out.
  A name that marks a mixture of experts without its total size (`17B-16E`, `8x7B`, `A3B` alone) says `size_unknown`, has
  `null` sizes and `fits: "unknown"`, comes last and is never `suggested`; once installed it is sized from its file.

## Extra runtimes

`GET /api/extra-runtimes` answers with `switched_on`, `read_at` (when the hardware was read), `best_pick` (`id` or null,
and `why`) and `runtimes`. Each runtime has `id`, `name`, `version`, `licence`, `licence_notice`, `official_project`,
`download_mb` (null when the project lists none for this machine), `requirements` (`needs`, `has`, `status` as `met`,
`not met` or `not sure`, `source`, `read_on`), `not_stated`, `reads` (kinds of model files), `can_run`, `greyed_out`, `why_not`, `can_be_installed`,
`install_note`, `installed`, `start_note`, `models` that use it, `held_back` (measured models that stay
on the normal runtime while the card or its driver can't be read, and why), `measured` (model and what was measured), `not_measured`
(models it was picked for that still wait for a comparison) and `went_back` (model and reason)
([how it works](configuration.md#extra-runtimes)). With `?model=<model>`, or `model` in the `check` below, a runtime that
can't read that model's file is greyed out too.

`POST /api/extra-runtimes` takes an `action`, only from the engine's own machine and not through a proxy (403):

| Body | What it does |
|---|---|
| `{"action": "check"}` | Reads the hardware again and answers with the list |
| `{"action": "install", "id": "extra-3", "agreed": true}` | Installs one. Without `agreed` true it answers 428 with the size and the licence to show, and downloads nothing. 409 when this machine cannot run it, nothing is pinned or it is already there; 502 when the download fails or is not the pinned one; 507 when the disk is too full |
| `{"action": "use", "id": "extra-3", "model": "<model>"}` | Notes the pick; the model stays on the normal runtime until `measure` finds this one faster. 409 with the reason when it can't run there |
| `{"action": "measure", "id": "extra-3", "model": "<model>"}` | Compares both runtimes and answers when it is done, which can take long. The model runs on the extra one from its next load when `helps` is true, otherwise on the normal one; `why` says it in words, `kinds` has the speeds, `questions` how many of the [40 questions](configuration.md#the-40-questions) were right on each side, `recorded` is false when nothing was decided, and `interrupted` says what stopped it, with nothing recorded. 409 while a model answers or another test runs, 400 for a remote model |
| `{"action": "normal", "model": "<model>"}` | The model runs on the normal runtime again |

`install`, `use` and `measure` answer 403 while `extra_runtimes` is not `true` in engine.json. With
[`api_keys`](configuration.md#api-keys) set, both routes need a key with `manage`.

## The card of a model

`GET /api/model-cards` loads and changes nothing. It answers with `cards` (`id`, `name`, `free_mb`, `total_mb` and `room_mb`,
the total less a safety margin), `models` and `note` (why no card is suggested, or empty). Each model has:

| Field | What it says |
|---|---|
| `model` | Its name |
| `gpu`, `set_by` | The choice that counts now (`auto`, a card id or a split) and where it comes from: `file`, `app` or `nothing` |
| `in_file` | `gpu` in `engine.json`, or null |
| `note` | Why a choice made in an app is not used, or empty |
| `fits`, `fits_why` | Whether the cards it is set to can hold it when nothing else is loaded: true, false, or null when that is not known, and why |
| `needed_mb`, `context_length` | The memory it needs at that context |
| `waits_for_next_load` | True while it is loaded on other cards than the ones it is set to |
| `suggested` | `gpu`, `split_mode` and `why` of `/api/gpu-layout`, or null. `split_mode` can only be set in `engine.json` |

`POST /api/model-cards` takes `{"model": "<model>", "gpu": ...}`, only from the engine's own machine and not through a proxy
(403). `gpu` is `auto`, a card id, a split such as `[{"id": "<card id>", "weight": 22}, {"id": "<card id>", "weight": 10}]`, or
`file` to go back to the setting in `engine.json`. It answers with `model`, `gpu`, `set_by`, `note`, `waits_for_next_load`
and `when`, a sentence that says from when it counts. A choice the setting in `engine.json` could not have answers 400, a
card the engine does not find 409, both with the reason, and nothing changes. With [`api_keys`](configuration.md#api-keys)
set, both routes need a key with `manage` ([how it works](configuration.md#choosing-a-card-from-an-app)).

## Model names

A pull of `hf.co/<owner>/<repo>:<quant>` ends by moving the model to a short name read from its file (see
[configuration.md](configuration.md#model-names)); the stream says `serving <pulled name> as <short name> (<label>);
<pulled name> still answers` before `success`. Every endpoint that takes a model name accepts the old name; lists
show only the short one, `/api/tags` and `/v1/models` with its `label` and, for a restricted model, `"restricted": true`,
and `GET /v1/models/<old name>` answers with the short name as `id`. Delete, copy and create refuse an old name (409)
instead of writing under it. Deleting a model drops its old names and retires its name.

`POST /api/rename` takes `{"model": "<name>", "new_name": "<short name>", "label": "<label>", "restricted": true}`;
`new_name`, `label` and `restricted` are optional. A call without `label` keeps the label, an empty `label` goes back
to the one read from the file, and a label over 200 characters answers 400. The answer is
`{"status": "success", "model", "label", "restricted", "old_names", "config_still_names"}`. A name that is taken
answers 409 and nothing is overwritten; a remote name answers 400. A rename may take a name the config
names (`internal_models`, `model_settings`, `extra_args`, `speculative`, `thinking_leakers`), and the model then gets
those settings (a name in `internal_models` hides it from the lists), but only when the request comes from the engine's
own machine (a loopback address); from anywhere else such a name answers 403. A model read in place from `model_roots`
answers 405; a rename during a pull answers 409.

## Chats longer than the context

When a chat no longer fits the model's context, the runtime refuses it. Unless the request says `"truncate": false`,
the engine then drops the oldest turn (a user message and everything after it up to the next user message, so tool
results stay with their call) and tries again, keeping system messages and the last turn. A single turn that is too
long still answers that error. A streamed chat is trimmed before its first line is sent. Each drop is logged.

## Making models

`/api/create` takes `model` (the new name) and any of: `from` (an installed model, or the digest of a blob sent to
`/api/blobs`), `files` (file name to digest, one `.gguf` model and at most one projector, whose name holds `mmproj` or
`projector`), `adapters` (file name to digest, each becoming a LoRA adapter the runtime loads), `template`, `system`,
`license`, `parameters` (an object), `messages` (a list of `{role, content}` that goes before every chat) and
`modelfile`, a recipe in the common format:

```
FROM qwen3:14b
PARAMETER temperature 0.2
PARAMETER stop "<|im_end|>"
SYSTEM """You are Arty."""
MESSAGE user "Who are you?"
MESSAGE assistant "Arty."
```

`FROM`, `PARAMETER`, `TEMPLATE`, `SYSTEM`, `LICENSE`, `ADAPTER` (a digest) and `MESSAGE` are read; fields given beside
the recipe win over it. The new model shares its blobs with the one it is made from (a hard link when the stores share
a disk; a copy otherwise, refused with 507 when it would leave less than `pull_keep_free_mb` free, as `/api/copy` is).
Every model, projector and adapter blob must be a GGUF file, or the create answers 400 and an existing model of that
name stays as it was. `quantize` answers 501, a path on the engine's machine as `from` answers 400, and remote and
internal names answer 409. A create runs only while no pull runs. A loaded model of the same name is unloaded so the next request uses
the new one. `/api/copy` (`source`, `destination`) writes a second manifest for the same blobs. It answers 409 while a
pull, create or delete is running.

Note: a template given to `/api/create` is stored and shown, but the runtime renders chats with the template inside
the model file, as it does for pulled models.

## Tool calls

The tools in a request go to the runtime exactly as sent, and the runtime's own tool-call grammar decides what a call
may contain. What the engine adds, for chats to local models (`/api/chat` and
`/v1/chat/completions`), is a check of the reply against the request's tools:

- `tool_choice: "required"` (or a named function): the reply must hold a valid call, that is a declared tool whose
  arguments parse and fit its schema. Free text beside the call is dropped. A JSON call written as plain text is turned
  into a call. If there is still no valid call, the engine asks once more with a short corrective message, and answers
  502 if that fails too.
- Automatic choice: when the reply text holds exactly one JSON object `{"name": ..., "arguments": {...}}` that names a
  declared tool and fits its schema, it becomes a tool call and leaves the text. Anything else stays text. Calls for
  tools that were not declared are never made up.
- A reply cut off by the length limit answers 502 only when a call in it is incomplete or invalid. Complete, valid calls
  pass, and `finish_reason` stays `length` to note the cut. When a retry was needed, the usage and timings of both
  attempts are added together.

Schemas are checked with a JSON Schema subset (types, enums, required, items, bounds, patterns, `anyOf`, `oneOf`). A
tool whose schema uses anything else (`$ref`, `allOf` and the like) has its calls taken as they come, with a log line.
Remote models are not changed.

Streamed chats to local models (`stream: true` on `/api/chat` and `/v1/chat/completions`) get the same checks while
streaming. Ordinary text is sent as it comes. Only text that could still turn into a call is held back: a `{` that is
followed by `"name"` or `"arguments"`, a `<tool_call>` tag or a code fence that leads to one. Text that cannot be a
call is released as soon as the next piece shows it, so plain text is never held more than a few characters (the
longest undecided opening is under 48 characters, plus any blanks before it). An object that opens like a call is
held until it is complete, then sent as `tool_calls` deltas if it is a valid call, or as the text it was if not.
`tool_choice: "required"` holds the whole reply, which is short, because free text is dropped anyway. Then:

- No valid call in a required reply: one corrective retry, before anything was sent, so a second failure is still a
  502 with the usual error body. Usage and timings of both attempts are added together.
- A call cut off by the length limit, with nothing sent yet, is a 502. If text already went out, the stream ends with
  an error event (an `error` object on `/v1/chat/completions`, an `error` line on `/api/chat`) and no `[DONE]`.
- A client that leaves while text is held closes the runtime's stream.
