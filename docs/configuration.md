# Configuration

`engine.json` is a JSON object. Every key is optional; an unknown key stops the engine with an error.

| Key | Default | What it does |
|---|---|---|
| `listen` | `127.0.0.1:11438` | Address and port the API listens on |
| `store` | `/srv/ai/arty-engine/models` | The engine's own store: pulls go here, and only these models can be deleted |
| `model_roots` | `[]` | Other engine stores, read in place, read only |
| `runner_binary` | `/srv/ai/arty-engine/runtime/server` | The model runtime binary the engine starts for each model |
| `library_path` | `["/srv/ai/arty-engine/cuda-12.8/lib"]` | Folders added to `LD_LIBRARY_PATH` for the runtime (the folder its binary is in is always added) |
| `state_dir` | `/srv/ai/arty-engine/state` | Logs of each runtime process and borrowed chat templates |
| `vram_budget_mb` | `11500` | Models are unloaded, least recently used first, to keep the loaded ones under this |
| `load_overhead_mb` | `700` | Added to each model's estimate for buffers |
| `default_ctx` | `12288` | Context size when a request, the model's `ctx` setting and the model's own parameters give none. A `default_ctx` written in the config always wins over the automatic size; left out, it is also the fallback when the automatic size cannot be worked out (see [Automatic context size](#automatic-context-size)) |
| `auto_ctx` | unset | Fill the gap with a context size worked out from the free memory. Unset means on when the config does not name `default_ctx`; `true` is on even when it does (`default_ctx` is then the smallest size used); `false` is off |
| `kv_cache_type` | `q8_0` | KV cache type |
| `flash_attn` | `auto` | Flash attention |
| `batch`, `ubatch` | `1024`, `512` | Batch sizes |
| `parallel` | `1` | Slots per model, or `"auto"` ([below](#slots-the-queue-and-priority)) |
| `queue_limit` | `256` | How many requests may wait for a slot, over all models; one more answers 429. Waiting background requests don't count against a voice or chat request |
| `background_wait_seconds` | `600` | After waiting this long a request moves up one step (background to chat, chat to voice) |
| `stop_background_for_urgent` | `false` | Stop a background answer when a voice or chat request needs its slot ([below](#slots-the-queue-and-priority)) |
| `carry_on_wait_seconds` | `3600` | How long an answer with `carry_on` may wait in all before it ends with an error ([below](#guests)) |
| `guests` | `{}` | A door of its own for guests, off while empty ([below](#the-guests-door)) |
| `voice_callers` | `[]` | Addresses or networks (`"192.0.2.7"`, `"192.0.2.0/24"`) whose requests may claim `voice` ([below](#slots-the-queue-and-priority)) |
| `owner_key_file` | empty | A file holding only the owner's key, readable by its owner alone (`chmod 600`); a request that carries the key may claim `voice`, and with `api_keys` set the key opens every route ([how](security.md#which-key-counts)) |
| `cache_ram_mb` | `1024` | The most RAM the prompt cache of each loaded model may take ([below](#memory-outside-the-card)) |
| `fit_target_mb` | `256` | Headroom the runtime leaves when it fits layers on the card |
| `compact_tool_json` | `true` | Writes tool definitions into the prompt without spaces (fewer prompt tokens) |
| `default_keep_alive` | `5m` | How long a model stays loaded after a request that names no `keep_alive`; `-1` keeps it loaded |
| `load_timeout_seconds` | `600` | How long a model may take to load |
| `main_model` | empty | A model the engine keeps loaded ([below](#the-main-model-and-idle-models)); empty for none |
| `prompt_disk_mb` | `2048` | The most disk all saved fixed prompts together may take ([below](#the-fixed-prompt-on-disk)); `0` turns saving off for every model |
| `capability_records` | `false` | `true` shows what each model can do in the model lists and the status, and refuses requests a model cannot serve ([how](api.md#what-a-model-can-do)) |
| `drain_seconds` | `0` | How long a request that is being answered may still take once its model is unloaded or the engine is stopped ([below](#unloading-while-a-model-is-answering)); `0` sets no limit on an unload and does not wait at all when the engine stops |
| `api_keys` | `{}` | Named keys that requests must carry, stored as hashes, each with its own limits ([below](#api-keys)); empty for no keys |
| `trainer_url` | empty | A controller that gets `/busy` and `/done` around GPU requests; empty for none |
| `pull_rate_bytes` | `4000000` | Download cap for pulls in bytes per second; `0` for no cap |
| `pull_keep_free_mb` | `2048` | A pull is refused (507) before it downloads anything when it would leave less than this free on the store's disk |
| `speculative` | `{}` | Per model: `{"draft": "<model>", "draft_max": 16, "draft_min": 0, "draft_p_min": 0.75}` or `{"spec_type": "ngram-mod", "ngram_min": 0, "ngram_max": 0}` |
| `internal_models` | `[]` | Models kept out of `/api/tags` (such as a draft model); they still answer by name |
| `model_aliases` | `{}` | Old names that keep answering as another installed model: `{"<old name>": "<model>"}`; hidden from lists, never chained ([names](#model-names)) |
| `restricted_words` | `[]` | Words that mark a model as restricted (single words, most specific first): found in a pulled model's names or download name, they come first in its short name, and a model whose name or label holds one is listed with `restricted: true` ([names](#model-names)) |
| `bench_report` | empty | The result file of a `bench/bench.py` run on this machine ([bench.md](bench.md)); `/api/formats` shows its speeds for installed models as measured ([which file to pull](api.md#which-file-to-pull)), and `/api/suggest` reads its code checks ([which model to run](api.md#which-model-to-run)) |
| `short_names_file` | empty | A JSON file of short names and the Hugging Face files they download from ([names](#model-names)); empty for none, and a file that is not there counts as none (one warning at start) |
| `thinking_leakers` | `[]` | Thinking models that write reasoning into their answer even when told not to; their streamed replies are held back until a leak is ruled out ([how](api.md#thinking-that-leaks-into-the-answer)) |
| `extra_args` | `{}` | Per model: extra runtime arguments, as a list |
| `rpc_workers` | `[]` | Other machines whose GPUs a model can be spread over: `"host:port"` or `{"address", "label", "memory_mb"}` ([rpc.md](rpc.md)) |
| `model_settings` | `{}` | Per model: when to use the workers, how to place the layers, [which card to use](#choosing-a-card-for-each-model), and runtime settings such as `keep_alive` ([idle time](#the-main-model-and-idle-models)), `loads_with` ([which models share](#which-models-may-be-loaded-together)), `parallel`, `kv_cache_type`, `threads`, `prompt_threads`, `cache_reuse`, `guess_ahead` ([guessing ahead](#guessing-ahead)), `expert_cache_mb` ([often used experts on the card](#often-used-experts-on-the-card); in MiB, off by default, speed not measured by us yet), rope scaling and LoRA adapters ([rpc.md](rpc.md#placing-a-models-layers)). A model may be named any way it can be asked for (`qwen3`, `qwen3:latest` and `library/qwen3` are one model; naming it twice is refused), and a name that matches no installed model is warned about at start |
| `runtime_url` | empty | A runtime zip at another address for `python3 -m arty_engine runtime install` (which then needs `--sha256`); empty for ArtyEngine's own release ([install.md](install.md#the-model-runtime)) |
| `allowed_hosts` | `[]` | Host names besides localhost, 127.0.0.1 and ::1 that requests may name in `Host` while the engine listens on loopback |
| `allowed_origins` | `[]` | Host names of web pages besides localhost whose requests (with an `Origin` header) are served |
| `gpu_backend` | `auto` | `cuda`, `rocm`, `vulkan`, `cpu`, or on a Mac with Apple Silicon `metal`; `auto` picks one at start ([how](#choosing-a-gpu-backend)) |
| `vulkan_for_old_cards` | `false` | `true` lets `auto` run an NVIDIA card that is too old for the configured CUDA build on the Vulkan runtime in `runtimes` ([how](#choosing-a-gpu-backend)) |
| `runtimes` | `{}` | Per backend: `{"runner_binary": "<path>", "library_path": ["<folder>"]}`; a backend not listed uses `runner_binary` and `library_path` above |
| `named_runtimes` | `{}` | Other runtimes a model can run on, by name: `{"<name>": {"runner_binary": "<absolute path or folder>", "library_path": ["<folder>"]}}`; a model picks one with `runtime` in its `model_settings` ([below](#a-second-runtime-for-some-models)) |
| `extra_runtimes` | `false` | `true` lets you install the [extra runtimes](#extra-runtimes) and pick one for a model; the list can be read either way |
| `extra_runtime_paths` | `{}` | Where you installed an extra runtime yourself: `{"extra-1": "<absolute path of its program>"}` ([below](#extra-runtimes)) |
| `remote_models` | `{}` | Outside OpenAI-compatible servers whose models the engine lists and forwards to ([below](#remote-models-outside-openai-compatible-servers)); never holds a key |

## The shipped config

The shipped `deploy/engine.json` is Arty's setup, not these defaults: a 24576 context, models kept loaded
(`default_keep_alive` `-1`), the Qwen3-0.6B draft listed as an internal model,
no thinking leakers, `gpu_backend` `cuda`, and a `short_names_file` kept next to the store (not in this repository;
until it is there the engine starts with no short names and says so once).

Before restarting the engine on a changed config, check it the way a start reads it:
`python3 -m arty_engine --config <file> --check-config` reads the settings, the short names file and the saved model
names, prints `config is good` or `config is not good: <why>`, and exits 0 or 1 without starting anything. A good
config is followed by a line about [the processor](#models-on-the-processor). It looks at the settings only:
`python3 -m arty_engine check --config <file>` also says whether the runtime, a model and the folders are there
([how](any-program.md#what-check-tells-you)).

## Model names

A model pulled by its Hugging Face name (`hf.co/<owner>/<repo>:<quant>`) is served under a short name read from its
file: the family, the size, `moe` and the active size for a mixture of experts, role words (`embed`, `reranker`,
`coder`, `vision`, `thinking`), any other words, and the full quant, such as `qwen3.6-35b-moe-a3b-iq4xs`,
`qwen3-8b-q4km` or `qwen3-0.6b-embed-q8` (a plain `_0` quant drops the `_0`). A label made from the same parts, such
as `Qwen3.6 35B MoE A3B IQ4_XS`, comes with it in `/api/tags` and `/v1/models` (`label`).

Naming fails closed. Words in the model's name, finetune, base name, repository or file name that are not plainly
the base model (the family, size, quant, role words, numbers and build words such as `instruct`, `gguf` or `qat`)
stay in the short name, at most three of them, and the model is listed with `restricted: true`. Words in
`restricted_words` come first, also count when they are in the owner's name, and mark a model whose name or label holds
them. Apps that read the flag keep such a model from ordinary accounts. `python3 -m arty_engine rename <model> --restricted` or
`--not-restricted` (or `restricted` in `/api/rename`) overrides what the names suggest.

When the short name is taken, `-2`, `-3` and so on are added; an installed model is never overwritten. A pulled model
never takes a name that the engine config names (settings, drafts, internal models, aliases) or that a deleted model
had: those names are retired, so a new model can't inherit a deleted model's settings, roles or labels. The Hugging
Face name stays an old name of the model: it still answers (in any letter case, and as `huggingface.co/...`), it is
hidden from the lists, and pulling it again downloads nothing. Deleting a model drops its old names and label, so its
Hugging Face name can be pulled again and comes back under a fresh name. A model installed under its Hugging Face name
before names were shortened keeps that name when it is pulled again; rename it by hand. Old names, labels, restricted
choices and retired names are kept in `model_names.json` in `state_dir`, so where a model came from stays on the machine
and out of any config that is shared.

Settings in the config (`model_settings`, `speculative` and its `draft`, `extra_args`, `thinking_leakers`,
`internal_models`) may name a model by any of its old names; the served name wins when both are named.

`python3 -m arty_engine rename <model> [<new name>] [--label <label>] [--restricted | --not-restricted] [--engine <url>]` (or
`POST /api/rename`, see [api.md](api.md#model-names)) renames a model in the engine's own store and sets or clears its
label; the name it had keeps answering. A label is at most 200 characters, and line breaks and other control characters
become spaces. A new name can't be a remote name, and only a rename run on the engine's own
machine may take a name the config names (it then gets that name's settings, and `internal_models` hides it). A rename never touches the config:
settings that still name the old name, drafts included, are listed in the answer, to be moved by hand.

`model_aliases` in the config names old names by hand, such as names other programs saved before a rename. A config
alias wins over one the engine recorded. An alias can't name a remote model, itself, or another alias.

`short_names_file` lists short names to pull without a source, each with the Hugging Face file it comes from and its
sha256: `{"qwen3-8b-q4km": {"source": "hf.co/<owner>/<repo>:<quant>", "model_sha256": "<64 hex>",
"projector_sha256": "<64 hex, only with a projector>"}}`. A short name pulled this way keeps its name. The engine
ships no such file.

## Choosing a GPU backend

`auto` picks `cuda` when `/dev/nvidia0` is there (`nvidia-smi` alone, without the device, does not count); otherwise
`rocm` when `/dev/kfd` and a render node of the amdgpu driver are there, `runtimes` lists `rocm` and the card's gfx
target (read from `/sys/class/kfd/kfd/topology/nodes/*/properties`) is one the ROCm build carries code for (the list
in [AMD GPUs](../README.md#amd-gpus)); otherwise `rocm` when `/dev/dxg` is there without `/dev/kfd` and `rocminfo`
shows an AMD card with such a target ([WSL2](amd.md#inside-windows-wsl2)); otherwise `vulkan` when a render node (amdgpu first) is there and `runtimes` lists `vulkan`;
otherwise `cpu`. On a Mac it picks `metal` on Apple Silicon and `cpu` on Intel, and only those two can be set there
([macOS](macos.md), not tried on a Mac yet). The engine logs its choice, the reason and the card's free memory once at start. A config without
`gpu_backend` or `runtimes` works as before: on an NVIDIA machine it resolves to `cuda` with the top-level
`runner_binary` and `library_path`. A request with `num_gpu: 0` runs on the CPU with `-ngl 0 --device none` and the
devices hidden: `CUDA_VISIBLE_DEVICES` empty for `cuda`, `ROCR_VISIBLE_DEVICES` empty for `rocm` (an empty
`HIP_VISIBLE_DEVICES` hides nothing), nothing more for `vulkan` and `metal`. With `cpu` every request runs that way, with both
variables empty.

An NVIDIA card can be too old for the CUDA build: a build for CUDA 12 needs compute capability 5.0, one for CUDA 13 needs
7.5. With `vulkan_for_old_cards` set to `true` and `runtimes.vulkan` listed, `auto` then picks `vulkan`, says so in the
reason, and still reads the card's memory with `nvidia-smi`. The CUDA version is read from the release folder's name and
the capability from `nvidia-smi`; when either cannot be read, or one card is new enough, `cuda` stays. This has been
tested against fakes only, not on a real card.

`/api/status` shows all of this under `hardware`: `ram` (`total_mb`, `available_mb`) and `vram` (`total_mb`, `free_mb`, the
card the engine reads; on an integrated chip only the part set aside for it), `null` where it cannot be read; `device` (the
one models run on) and `devices` (every one found), each with `name`, `vendor` and `kind`; `device_kind` (`discrete`,
`integrated`, `unknown`, or `none` when models run on the processor); `backend`, `backend_reason`, and `advice`, one
sentence that says what is used and, when a fitted device is not used or a card is too old for the CUDA build, which setting
changes that. An AMD device is told apart by the revision of its `gpu_metrics` file, an Intel one by its place on the PCI
bus. The devices are read once, the memory at each request. RAM is read on Linux and macOS, render
devices on Linux only. On Apple Silicon `vram` is the part of the same RAM that the graphics may use, not memory beside it.

## Models on the processor

When a model, or some of its layers, runs on the processor, the engine picks the thread counts itself. It reads the
processor once at start: the cores it may use, which of them are performance and which efficiency cores, the sockets,
and whether AVX2, AVX-512, AMX and, on ARM, the dot product instructions are there. A container or service held to some cores or to a CPU quota counts only
those. On Linux it reads `/proc/cpuinfo`, `/sys/devices/system/cpu`, the process affinity and the cgroup quota
(versions 1 and 2); on Windows and macOS it asks the system. Where Linux names kinds of cores, only the cores it lists as
performance cores count as such. A processor that cannot be read is `null` in the state, and the runtime's own
defaults stay.

| Setting in `model_settings` | Without it | Runtime argument |
|---|---|---|
| `threads` | Generation uses one thread per usable performance core, less one that stays free when there are 4 or more, never below 1 | `-t` |
| `prompt_threads` | Reading the prompt uses one thread per usable core, performance and efficiency | `-tb` |

On a chip with both kinds of cores, on Linux and Windows, generation is also bound to the performance cores (`-C`) and
prompt reading to every usable core (`-Cb`). It is not bound when `numa` is set, which places threads its own way, or
when generation gets only one thread, which the runtime does not move to the mask.

The engine leaves the runtime's defaults alone when:

- `threads`, a request's `num_thread`, a thread or core argument in `extra_args`, or the runtime's own environment
  variable for threads is set: what is set by hand always wins, and `prompt_threads` then only applies when it is set too;
- the model is not known to use the processor. It is known to when the load is CPU only, `gpu_layers` or `num_gpu` is
  below the model's layer count, `tensor_overrides`, `cpu_moe`, `cpu_moe_layers` or `kv_offload: false` keep work off the card,
  the automatic context size chose `gpu+ram`, or the weights and cache are larger than the free memory of all cards
  together. A model that only just fails to fit can be missed, and then runs as before;
- the runtime is not a release this engine pins ([install.md](install.md#the-model-runtime)), since its arguments are
  not known.

The runtime package holds one processor library per instruction set level and picks the best one the processor can run
when it starts, so the engine does not choose one. `cpu_library` in `/api/ps` names the one that was loaded (`null` where it
cannot be read, such as macOS). `/api/status` shows the processor under
`processor`, with what a CPU-only load on the default runtime gets (no thread counts, and why, when it gets none);
`/api/ps` shows `threads`, `prompt_threads`, `bound_to_performance_cores` and `why` for each loaded model.
The same is logged once at start and printed by `--check-config`. `bench/bench.py --parts cpu` compares thread counts
([bench.md](bench.md)).

RPC workers keep their own `threads` setting ([rpc.md](rpc.md#the-worker-side)).

## The main model and idle models

A loaded model goes to sleep (its runtime process stops) once it has been idle for its keep-alive time: the request's
`keep_alive`, else `keep_alive` in the model's `model_settings` (such as `"30m"`, `"45s"`, `0` or `-1`), else
`default_keep_alive`. It never goes to sleep while it is answering, and the next request for it loads it again.

With `main_model` set, that model is kept warm:

- it is loaded when the engine starts, and it does not use `default_keep_alive`: it stays until `keep_alive` in a request
  or in its `model_settings` puts it to sleep;
- it is only loaded this way when it fits beside what is already loaded, in `vram_budget_mb`, the free memory and the
  [memory outside the card](#memory-outside-the-card), and no model is answering. Nothing is ever unloaded for it. A
  request for another model may unload it as usual, and it comes back once there is room;
- a request for another model stops a warm load that is still running;
- after a crash, or a load that fails or hangs past `load_timeout_seconds`, it is tried again after 5 s, then 10, 20 and
  so on up to 10 minutes. Five minutes of running puts the wait back to 5 s;
- once it is unloaded (`keep_alive: 0`, a delete) or has gone to sleep, it stays that way until a request asks for it.

The trainer controller (`trainer_url`) is not told about a warm load, so it never interrupts training; the load only
happens when the card has the memory free. A model set to `rpc: always` is not kept warm. `/api/status` shows the state
under `main_model` (`loaded`, `waiting` with the reason, or `asleep`).

## API keys

Without `api_keys` the engine asks for no key. With at least one, every request needs a valid one, also from the engine's
own machine; only `/` and `/health` stay open.

```
$ python3 -m arty_engine key laptop
key (shown this once): arty-key-...
add to api_keys in the engine config and restart the engine: {"laptop": {"hash": "sha256:..."}}
```

The config holds the hash only, and an entry with the key itself stops the engine at start. A client sends the key as
`Authorization: Bearer <key>` or `x-api-key: <key>`; `Authorization` decides when both are sent. The owner's key
(`owner_key_file`) needs no entry ([which key counts](security.md#which-key-counts)). Each entry may also have:

| Setting | What it does |
|---|---|
| `requests_per_minute` | Requests of any kind the key may start within 60 seconds |
| `max_concurrent` | Requests of the key that may run at the same time |
| `models` | The only models the key may use, by any name they answer to. The lists still show the others |
| `manage` | `true` lets the key delete, pull, make, copy and rename models, send blobs, start a load test, a guess test or a tuning, list and change the [extra runtimes](#extra-runtimes) and the [card of a model](#choosing-a-card-from-an-app), read the logs, unload a model by an empty prompt with `keep_alive: 0`, save, restore or erase a slot, choose one with `id_slot` and set the scales of `/lora-adapters`; without it those answer 403. It reaches every model, so it can't be combined with `models` |

A missing or wrong key answers 401, something the key may not do 403, and a limit that is reached 429. The counts start
again when the engine does. `python3 -m arty_engine rename`, `formats`, `guess-test`, `tune`, `gpu-layout`, `model-cards`, `extras use` and
`extras normal` send the key in the environment variable `ARTY_ENGINE_KEY`; the scripts in `tools` and `bench` send none.
The random key each model runtime gets is separate and works as before.

## Unloading while a model is answering

An unload (`keep_alive: 0` with an empty prompt, a delete, a rename) of a model that is answering waits for the answer,
and the memory is freed after it. A new request for the model in the meantime keeps it loaded. With `drain_seconds` at
its default of `0` the wait has no limit. With a number of seconds, requests still being answered after that long are
cancelled first: the client gets a 503, or an error at the end of a stream that had begun, and the request is not
asked again. A model that goes to sleep on its own is never cut short.

When the engine is stopped (SIGTERM or Ctrl+C) it stops the runtimes at once. With `drain_seconds` it first closes its
port, starts no new loads, and gives the answers in progress that long to finish; a second signal ends the wait. A
second signal also ends a runtime that is slow to stop at once, with or without `drain_seconds`. Keep `drain_seconds`
below the service's own stop limit (systemd's `TimeoutStopSec`, 90 s unless the unit says otherwise). Answers from remote
models are not waited for.

## Which models may be loaded together

Any models may be loaded at the same time as long as they fit. `loads_with` in a model's `model_settings` narrows that: it
lists the models it may be loaded beside, and an empty list means it is only ever loaded alone.

```json
{"model_settings": {"qwen3:14b": {"loads_with": ["nomic-embed-text"]}, "looker:9b": {"loads_with": []}}}
```

- Two models share only when neither one's list leaves the other out. A model without the setting allows every model.
- The rule is checked before a load, on the card and on the processor. A loaded model that may not stay is unloaded
  first; when it is answering, the load waits for it, up to 10 minutes, and then fails with the reason.
- The main model is not kept warm beside a model it may not share with; it comes back once that one is gone.
- A draft model is part of the model it drafts for, so it needs no entry.

## Memory outside the card

Every loaded model also takes some of the machine's memory. When the engine runs under a memory limit of its own (such as
`MemoryMax` in the shipped service, or any control group above it), it looks at that limit before it loads a model beside
another one. If the new model does not fit under it, idle models are unloaded first, the longest unused one first, as for
the card's memory. Without such a limit nothing is unloaded for this reason.

- **What is used** is read from the control group: the engine and all its runtimes together. Files the kernel only keeps in
  memory, such as the model files, don't count, because the kernel drops them before it kills anything. 10 percent of
  what is left, at least 512 MiB, is kept free.
- **What the new model needs** is an estimate at its first load: 512 MiB and an eighth of its files for its runtime, at most
  2048 MiB, its prompt cache (`cache_ram_mb`, or `--cache-ram` in its `extra_args`; none for an embedding model), and the
  part of the model that does not go onto the card, whatever the load mode: with `gpu_layers` set by hand the share of the
  layers above it, with `tensor_overrides` or `-ot` to anything but a card the runtime sees (such as `CUDA0`) the whole model. The 2048 MiB come from a 27B model whose runtime had
  3.1 GB of its own with a prompt cache of 1 GB. An [extra runtime](#extra-runtimes) always counts with 2048 MiB at its first load.
- **After a load** the engine knows what the runtime really took under the limit, and goes by that and the prompt cache, or
  by what the runtime had grown to when it was unloaded, if that was more. This holds until the engine restarts, for the
  same model file, load mode, split, slots and other settings, and the same or a smaller context. The number of threads may
  differ. Any other load counts with the estimate again. It is only measured while no other model answers.
- **What stays**: a model that is answering or has a request waiting, and the `main_model` when the new model is the smaller
  one. The new model is not refused and does not wait for them. It loads beside them, and the log says that the memory
  is short.

The prompt cache of a loaded model fills up over time, and only what it takes at that moment is counted. So two models can
still pass the limit later. The kernel then kills one runtime, and with `OOMPolicy=continue`, as in the shipped service, only
that one: the engine and the other models go on, and the next request loads the model again. An answer that nothing was
sent of yet is asked once more on the fresh runtime. If that one dies too, the request ends with an error. A streamed
answer that had begun ends with an error. To keep more models loaded, raise `MemoryMax` or lower `cache_ram_mb`.

The log says why a model left: `unloading A to make room for B: it needs ~3072 MiB of the machine's memory and 2658 MiB is
usable under the engine's limit`, or `it needs ~9000 MiB on the card`.

## The fixed prompt on disk

Programs often send the same long setup at the start of every chat, and the runtime reads it again after every restart,
load or swap. The engine can keep the processed setup on disk and put it back right after a load, before the first
request is answered. Nothing is saved unless both hold:

- `prompt_on_disk` is `true` for the model in `model_settings` (it is off by default, for the main model too);
- the request marks its fixed part with `fixed_prompt` ([api.md](api.md#marking-the-fixed-prompt)).

Only the marked text, and what the chat template puts before and between it, is read, saved and restored. It ends where
the tokens are the same whatever follows. Tools are saved only when the request marks them as fixed too (`"tools": true`).
Without that, a template that writes the tools before the system message leaves too little to save. A template that writes
them after the marked text ends the saved part before them, marked or not. Other tools, or the same ones in another order,
are read afresh and saved as a state of their own. Under 1,024 tokens nothing is saved.

A state without tools is common to every caller. One with tools belongs to the [API key](#api-keys) that marked them:

- It is restored only by a load that a request with that key causes. The load that keeps the main model warm has no key,
  so with `api_keys` set it restores only states without tools. Without `api_keys` every load restores either kind.
- Another key that marks the same tools gets a state of its own, also a key with `manage` and the owner's key.
- It is removed at the next start when the key is gone from the config or was made anew, when the key's `models` no longer
  list the model, and when `api_keys` is switched on or off.
- Marking needs no `manage`. Saving and restoring count towards neither `requests_per_minute` nor `max_concurrent`, and
  the limits on files and size below are shared by all keys.

Saving waits until the model has been idle for 60 s. The engine then has the runtime read the marked text alone into slot
0 and save that slot. This takes the slot from the last chat, so that chat's next turn may be read again once. A request
that comes during the reading ends it, and the engine tries again later. While the runtime writes the file, which it
cannot interrupt, a request for that model waits until the write is done, at most 12 s: the write gets 10 s and a check
whether the runtime still answers 2 s. After that the request goes to the runtime, which answers it as soon as its own
write ends. The runtime is only stopped when it no longer answers that check.

A save that was too slow or failed for any reason is not tried again until the marked text, the model or its settings
change, or the engine restarts; `problems` in the status says so.

A saved state belongs to one launch: the model's digest and files (size and time of change), the runtime release, the GPU
backend, the chat template, the runtime's environment variables, and every argument the runtime was started with, such as
context size, cache type, threads, layers and `extra_args`. After any change it is ignored and a new one is written. With
an automatic context size the context can differ from load to load, and with `parallel` at `auto` the slots can, so set `ctx`
and a number of slots for the model. The state used last is restored at every load of the model, whichever request causes it. The runtime itself compares the restored tokens with
each request and reuses only the start that is the same.

A file is checked against its sha256 before each restore. A damaged, unfinished or unknown one is removed and never
given to the runtime. A restore that fails, or takes longer than reading took (at least 2 s, at most 10 s), is given up,
its file is removed and the slot is emptied; if that fails too, the model is loaded again without it.

At most 4 states are kept, within `prompt_disk_mb`; the one unused for longest goes first. Nothing is written when it
would leave less than `pull_keep_free_mb` free. A model's files are removed when it is deleted, renamed or replaced, and
within about a second of switching `prompt_on_disk` off or setting `prompt_disk_mb` to `0` in the settings file. That is
the only change the engine takes from the file while it runs. Not saved: embedding models, models spread over RPC workers,
a runtime that is not a release this engine pins, and a runner whose adapters were changed through `/lora-adapters`.

`/api/status` shows this under `saved_prompts`: `limit_mb`, `most_files`, `size_bytes`, `on_for` (loaded models it is on
for), `problems` (the last reason nothing was saved or restored, per model) and `saved`, with for each state `model`,
`tokens`, `size_bytes`, `saved_at`, `read_seconds` (how long reading the marked text took when it was saved),
`save_seconds`, `restored_at` and `restore_seconds` (the last restore, with its check).

## Guessing ahead

The runtime can guess the next words by looking them up in the chat itself, which can help when an answer repeats text
it was given, as a code edit or a rewrite does. No second model is involved. Some model files also carry extra prediction
layers, with which the runtime can draft the next words of any text. `guess_ahead` in `model_settings` says whether a
model guesses:

- `auto` (the default): off until the model has been measured on this machine, then on only when the measurement says so;
- `on`: the lookup in the chat is on, whatever a measurement says. Prediction layers are only ever switched on by `auto`
  after a measurement, or by hand with `spec_type` in `speculative`;
- `off`: off.

The engine does not assume what the runtime calls this. It reads the runtime's `--help` and takes the option whose list
of values holds `ngram-` types, choosing `ngram-mod` when it is listed. With a runtime that lists none, nothing is added
to its command line and the status says so.

Whether a model guesses is decided when it starts, and nothing waits for the help. With `on` and a runtime whose help is
not known yet, the model starts without guessing, the help is read beside it, and the next start uses it; a help that could
not be read is tried again at the next start. What was read is kept in `state_dir/guess_lookups.json` until the runtime
changes. A runtime that is replaced or moved never unloads a model that is running.

### Measuring

Nothing is measured until the owner asks:

```bash
python3 -m arty_engine guess-test <model>
curl -s localhost:11438/api/guess-test -d '{"model": "<model>"}'
python3 -m arty_engine guess-test <model> --type ngram-mod --type draft-mtp
python3 -m arty_engine guess-test <model> --thinking
curl -s localhost:11438/api/guess-test -d '{"model": "<model>", "types": ["ngram-mod", "draft-mtp"]}'
```

Any type of guessing the runtime's `--help` lists can be compared: the `ngram-` ones, which look words up in the chat, and
the `draft-` ones, the drafters. Without `types` the test compares the lookup named above and every drafter this model
can use:

- a drafter with `mtp` in its name needs prediction layers in the model file (the header names them and the tensors are
  there);
- every other drafter needs a second model, so it is compared only when the test names one
  ([below](#a-small-model-that-guesses-for-a-big-one)) or when `speculative` names a `draft` for the model. What is set by
  hand in `speculative` wins, so that second kind of test shows the speeds, records nothing and switches nothing on.

A type that the help does not list, or that this model cannot use, answers 409 with the reason. The best type that passes
the rule below is the one `auto` uses; `types` in the answer has the result of each. A later test
of the model replaces the result of the one before. With `tune` only the lookup is tried.

A model that `auto` leaves off because it reads pictures, or because its guessing is set by hand in `speculative` or
`extra_args`, is only compared: its text answers are timed with and without guessing, nothing is recorded and nothing is
switched on. The settings by hand are left out of both sides and stay as they are in the settings file. For a model that
reads pictures `note` in the answer says that pictures were not measured. `types` has what each type gained. Guessing set in the
runtime's own environment cannot be left out, so that model is refused, and so is `--draft` for a model with an entry in `speculative`.

The test unloads every idle model, then loads this one twelve times, by turns without and with guessing (six more for each further type), and asks at
temperature 0 with the same seed: a code edit, a rewrite and a free question, in short answers. Each pair of loads gets
prompts of its own, of the same length and kind, so no runtime is asked the same thing twice, and the first answer after
each load is thrown away. The runs make two separate measurements of three runs each way, judged on their medians. It
saves for each kind the tokens per second both ways and the share of guesses the runtime accepted, the extra card memory
and the extra memory of the runtime process (read on Linux only; `null` where it cannot be read). Like the load test,
it takes requests only from the engine's own machine, is refused while a model is answering or loading, and stops at once,
recording nothing, when a request needs the engine.

`auto` switches guessing on only when one kind gains at least 10% in both measurements and none loses more than 3% over all
runs, and the answers were the same text with and without it. The same comparison is made for a structured answer, a grammar, and, where the model has
them, a tool call and a thinking answer, and with `parallel` above 1 for requests running together (`auto` is
measured with one slot, the number a model that guesses gets). A difference or a failure in any of these keeps `auto` off for the model, with the reason in the status. `on` is the owner's own choice
and stays on; the status then says that the answers differed.

When a drafter is compared, or `--thinking` (`"thinking": true`) asks for it, and the model can think, thinking is timed as a kind of text of its own, once as it is and once
with a request that asks for no guesses. When drafting is over 3% slower while thinking, and the runtime made no guesses
in the second request and was not slower there, the drafter rests in chats that think and that loss does not count
against it. When the runtime does not follow the request, the loss counts and the drafter stays off. The engine cannot
change this in the middle of an answer, so a resting drafter rests for the whole answer. It does so for `/api/chat`,
`/api/generate` and `/v1/chat/completions`, in every chat that does not switch thinking off (`think: false`, or
`enable_thinking: false` in `chat_template_kwargs`); other routes keep the guesses.

A result belongs to the model file, the card, the runtime version and the settings the runtime was started with (such as
`parallel`, `kv_cache_type`, `gpu_layers`, rope scaling, `extra_args`, the context settings and the runtime's own environment
variables). When one of them changes it is void, guessing is off again from the next start and the status says which changed.
A request's own options, such as `num_gpu`, count for the load they cause; its context length does not. Results are kept in
`state_dir/guess_ahead.json`.

### A small model that guesses for a big one

A small model of the same family can guess for a big one. Name an installed one and the test measures the pair:

```bash
python3 -m arty_engine guess-test <model> --draft <small model>
curl -s localhost:11438/api/guess-test -d '{"model": "<model>", "draft": "<small model>"}'
```

When the pair wins, `auto` uses it from the next start of the model on. It follows the rules above, and three more:

- the gain must also be larger than the spread of the runs (`spread` in the answer: the distance between the fastest and
  the slowest run, as a share of the middle one);
- both models must fit on the card together with the room the engine keeps free. When they do not, the test is refused. A
  later start that finds too little room loads the model without the pair and says so; no other model is unloaded for it;
- both must be installed here. A model of a remote server is refused, and nothing is downloaded.

The result belongs to everything named above and to the small model and its file, the driver, the version of the engine
and the context. When one of them changes the pair is off until it is measured again. With automatic sizing the context follows the
free memory, so give the model a `ctx` or a `max_ctx` in `model_settings` to keep it the same, and one that leaves room for both.

A pair is put off, with a line in the engine log and the reason in the status, when the model does not load with it but
does without it, when the runtime dies while using it, or when the middle speed of its last 8 comparable answers is
below the slowest speed measured without it. Comparable are answers of 32 tokens or more to a prompt of at most 2048, because the
measurement uses short prompts too. Requests of a key without [`manage`](#api-keys) never put a pair off. The model is then unloaded after that answer and starts without the pair next time. A
new test puts it back when it wins again.

`"guess_ahead": "off"` in `model_settings` switches a pair off for good. `speculative` with a `draft` switches one on by hand,
whatever a test says.

### What wins, and where it is off

- A model with an entry in `speculative`, a speculation argument in `extra_args`, or the runtime's own environment
  variable for it, keeps exactly that; `guess_ahead` adds nothing.
- Embedding models never guess.
- A model that reads pictures would be measured without them, so `auto` leaves it off; `on` works.
- A result measured with the card is not used by `auto` for a request that runs on the processor (`num_gpu: 0`).
- A model that is spread over RPC workers cannot be measured.

`/api/ps` and `/api/status` show `guess_ahead` for each loaded model: `setting`, `on` and `why` in words, and `draft` when a
measured small model guesses for it. `/api/status`
also lists under `guess_ahead` every measured or started model with its `measurement`.

## Load modes and load times

The runtime can read a model file memory mapped (its default), with direct reads that bypass the file cache, or memory
mapped and locked in RAM. Which is fastest depends on the disk, so the engine only picks one after timing it, and the
owner starts that test:

```bash
curl -s localhost:11438/api/load-test -d '{"model": "<model>"}'
```

It needs no key: any program on the engine's own machine can start it, and a proxy there that adds no forwarded header
passes too ([Security](security.md#the-load-test)).

The test unloads every idle model, then loads this one once per mode, dropping its files from the file cache first, and
times each from the start of the load to the first one-token answer. It is refused while a model is answering or
loading, and stops, recording nothing, as soon as a request needs the engine (a request waits at most for one first
answer). The result is kept in `state_dir/load_times.json` for that file (path, size and time of change) on that disk
(file system, device and kind) with that runtime (its name and release), so a replaced file, a moved one or a changed
runtime is unknown again. Times saved before the runtime was part of this are not used; run the test again. A saved entry
that is not valid is dropped with a line in the log.

Later loads pass the fastest timed mode (`-lm`); a mode replaces memory mapping only when it was at least 5% faster.
Nothing is added to the command line when:

- `load_mode` is set in `model_settings`, a request's `use_mmap` or `use_mlock`, a load mode argument in `extra_args`,
  or the runtime's own environment variable for the load mode: what is set by hand always wins;
- the file has no timed load on this disk with this runtime;
- the disk cannot be told. Only Linux is read (`/proc/self/mountinfo` and `/sys`), and only ext2, ext3, ext4, XFS,
  Btrfs and F2FS on a device that says whether it rotates. ZFS, network and overlay file systems, Windows and macOS are
  unknown;
- the runtime is not a release this engine pins, or the model is spread over RPC workers.

Direct reads are only tried on ext4, XFS, Btrfs and F2FS. Locking is only tried or used when the model (with its
projector and draft) is at most half of the free RAM, leaves 2 GB free, and fits the engine's lock limit
(`ulimit -l`). That limit is small by default, also under systemd, so set `LimitMEMLOCK=` in the service to allow
locking. A lock the runtime says it could not take is neither recorded nor reported as used.

`/api/status` shows under `load_times`, for each model the engine loaded: `last_load_seconds` and
`typical_load_seconds` (from starting the runtime until it is ready, median of the last 20), `last_swap_seconds` and
`typical_swap_seconds` (the same plus unloading the models that had to make room; `null` until that happened),
`load_mode` (`null` when the engine passed none) and `why`. `/api/ps` shows `load_mode` and `load_seconds` for each
loaded model. A memory mapped model can be ready before all of it has been read, which the load test's first answer
counts and these two numbers may not.

## Tuning a model for this machine

Which launch settings are fastest depends on the card, the processor and the model. The owner can have the engine try a
small set of them and keep the fastest. It never runs by itself:

```bash
python3 -m arty_engine tune <model>
curl -s localhost:11438/api/tune -d '{"model": "<model>"}'
```

It unloads every idle model, then loads this one once per try and reads four fixed prompts of 1,200 tokens or so with a
reply of 64 tokens each. The first warms the runtime up, the other three are measured and the middle one counts. The
current settings come first, then each setting in this order, on top of the best so far:

| Setting | Values tried | When |
|---|---|---|
| `expert_split`: expert layers kept in RAM (`cpu_moe_layers`, with `gpu_layers` `all` and `fit` off) | All of them, then half way down to the fewest that fit, then that fewest | A mixture of experts model that does not fit on the cards |
| `batch`: `batch` and `ubatch` | 1024 and 256, 1024 and 1024, 2048 and 2048 | Always |
| `threads` | Half and all of the performance cores | The model is known to use the processor ([when](#models-on-the-processor)) |
| `cache_type`: `kv_cache_type` | `f16`; smaller types than the default cost quality, so they are not tried | Always |
| `guessing_ahead`: `spec_type` | `ngram-mod` | A model without a projector that uses a card, unless [`guess_ahead`](#guessing-ahead) is `on` or `off`, a valid measurement has decided it, or the model has several automatic slots. A tuning never picks a draft model; [a test of the pair](#a-small-model-that-guesses-for-a-big-one) does |
| `expert_cache`: `expert_cache_mb` | The card memory left beside the best so far, in steps of 64 MiB; unless the split is set by hand also with all expert layers in RAM | The runtime has [an option for it](#often-used-experts-on-the-card) and the model does not fit on the cards |

Where the runtime has no such option, `expert_cache` is not tried and the result says so under `skipped`.

Speeds are weighed as one request: the seconds a prompt of 1,000 tokens with a reply of 250 would take. A value replaces
the best so far only when that is at least 5% less. How much guessing ahead helps depends on the text, so its gain in
real chats can be smaller or larger than measured.

- One try, its load included, may take `try_seconds` (180, at most 900) and all of them `total_seconds` (1200, at most
  7200): `--try-seconds` and `--total-seconds`, or the same names in the request. When the total is used up, the best so
  far is saved.
- A value that would need more memory than is free, after the margin of the [automatic context
  size](#automatic-context-size), is not tried. A model whose current settings need more than is free is refused, and so
  is one that needs RAM on a system whose free RAM cannot be read (Windows).
- When the current settings fit on the cards, a value that would move a part of the model to RAM is not tried.
- When a value fails, the remaining values of that setting are left out.
- It is refused while a model is answering or loading, and stops, saving nothing, as soon as a request needs the engine
  or the client that asked for it closes its connection.
- Embedding models, models spread over RPC workers, contexts under 2,048 tokens per slot and runtimes this engine does
  not pin are refused.

The winner is saved in `state_dir/tuning.json` for this machine (GPU backend, cards and cores), the model's files (path,
size and time of change), the runtime, whether it runs on the processor only, whether it [guesses
ahead](#guessing-ahead), the `parallel` setting, the slots it had and the [chosen cards](#choosing-a-card-for-each-model). After a change of any of these the model runs as if
it was never tuned, or with the winner of an earlier tuning in the same state. What was tried, the speeds, what was left out and why the winner won are in
`state_dir/tuning/<model>.json`, which the next tuning of that model replaces.

Later launches use the winner, but a value set by hand always wins: in `model_settings`, `speculative`, `extra_args`, a
request's options, the runtime's own environment variables for the layers and threads, or `kv_cache_type`, `batch` and
`ubatch` written in the config, even with their default value. Such a setting is not tried either. The shipped config
names `kv_cache_type`, so take that line out to have it tuned.

The context size is chosen as before. When less memory is free than during the tuning, more expert layers stay in RAM, or
the settings that take memory are left out of that launch. They are also left out when the model fits on the cards
without them and would partly run from RAM with them. A saved expert cache is left out first. The engine log says why. When
the runtime has no option for a saved expert cache, `why` under `tuned` in `/api/ps` says that instead.

A load decides in this order: whether the model guesses ahead, then the [automatic slots](#slots-the-queue-and-priority),
then the winner for exactly that guess and number of slots. The context of all slots together is counted in the memory a
winner needs, and with several automatic slots a winner's larger batch or cache type is left out when it would not leave
room for them all. When a load fails, the winner is dropped first and the slots are lowered after that.

A winner that does not load is left out and the model is loaded again without it. When that works, the winner is marked
`failed` and is not used until the model is tuned again. A saved value that the tuning could not have picked, such as more
threads than the processor has cores, is not used either. To forget all winners, remove `tuning.json` with the engine
stopped.

`/api/status` lists the winners under `tuning`; `/api/ps` shows `tuned` for each loaded model: the `settings` in use
and `why`.

### Often used experts on the card

A mixture of experts model that is larger than the card keeps experts in RAM, which is slower. A runtime that keeps copies
of the most used ones on the card could win some of that back. `expert_cache_mb` in `model_settings` asks for it: the
card memory for these copies, a whole number of MiB. **It is off by default**: only setting it, or a
[tuning](#tuning-a-model-for-this-machine) that found it clearly faster, switches it on.

The release `runtime-b12232-ptq` lists an option for this, `--moe-cache-mib`; other releases may not have it. **We have not
measured its speed yet**, so let the tuning decide. The names the engine knows are in one table, `KNOWN_OPTIONS` in
`arty_engine/expertcache.py`. A name belongs there only when a runtime's own help text shows it and its value is a number
of MiB.

When the setting is used, the engine asks the runtime for its `--help`, for at most 10 seconds and 1 MiB of text. Other
models can load meanwhile. It asks again after the runtime has changed, and 10 minutes after a question that failed. The
load is refused, before any model is unloaded, with the reason when:

- the help does not list the option, or could not be read;
- the model has no expert layers;
- the card, with every loaded model gone, has too little room for the copies beside the part of the model that has to be
  there. Without a layout set by hand that part is everything but the experts. When the free memory cannot be read, or the
  model would use RPC workers, this is not checked.

The copies count in the memory estimate and in the [automatic context size](#automatic-context-size). A load on the
processor and one on an extra runtime leave the setting out, and an extra runtime counts no memory for it. When an extra
runtime fails and the model goes back to the normal one, it loads without the copies if they cannot work there, and the
engine log says so.

## A second runtime for some models

Every model runs on the default runtime (`runner_binary`, or the backend's entry in `runtimes`) unless its
`model_settings` name another one. A second runtime is useful for a model in a format the default runtime cannot
read yet, such as the PTQ1_0 models that need `runtime-b12232-ptq`. Install it beside the default one
([install.md](install.md#a-second-runtime-beside-the-default-one)), give it a name, and name it for the models that
need it:

```json
"named_runtimes": {
  "ptq": {"runner_binary": "/srv/ai/arty-engine/runtime/runtime-b12232-ptq-linux-cuda-12.8-x64"}
},
"model_settings": {
  "example-model:ptq1_0": {"runtime": "ptq"}
}
```

- `runner_binary` names the release folder the runtime was unpacked into, or the binary inside it. It must be an
  absolute path to a release folder inside the runtime folder (the folder that holds the default `runner_binary`,
  where `runtime install` puts every runtime), or to a file inside such a folder, also after links are followed. It
  can't be the runtime folder itself or the default runtime's server, and a binary it names must be executable. A
  path that breaks one of these rules stops the engine at start, with a message that names the entry and says to fix
  it or to remove it from engine.json together with every model setting that names it. A release folder that is not
  installed yet, or whose server is missing or not executable, does not stop the engine: only that runtime's models
  are refused when they load.
- `library_path` is optional; without it the second runtime gets the same library folders as the default one (the
  CUDA libraries, on an NVIDIA card). The second runtime's own folder always comes first, so its own libraries win.
- `default` is the name of the default runtime and can't be used for another one. `"runtime": "default"` is the
  same as naming no runtime. A `runtime` that `named_runtimes` does not list stops the engine at start.
- When the second runtime is not installed where its entry says, a request for one of its models fails with a message
  naming the runtime; the engine log names the path it looked at. The engine never falls back to the default runtime
  for such a model, and nothing is unloaded to make room for it. The other models are not affected.
- A model on a second runtime never uses RPC workers, because the workers run the default runtime; `"rpc": "always"`
  together with a second runtime stops the engine at start.
- Everything else about the model (VRAM budget, context, `extra_args`, speculation, layer placement) works as it does
  on the default runtime. Only one model holds the card at a time when it needs the whole budget, whichever runtime
  it runs on.
- `/api/ps` and `/api/status` show `runtime` (`default` or the name) and `runtime_release` for each loaded model.

Older engines do not know `named_runtimes` or the `runtime` setting and refuse to start with either in engine.json.
To go back to an older engine, take both out of engine.json first, then put the older code back.

## Extra runtimes

Some other projects make runtimes for one kind of card or for very big models. The engine lists them, says whether this
machine can run each one, and keeps every model on the normal runtime until you decide otherwise. Nothing is downloaded
on its own.

```bash
python3 -m arty_engine extras
python3 -m arty_engine extras install extra-3
python3 -m arty_engine extras measure extra-3 example-model:8b
python3 -m arty_engine extras normal example-model:8b
```

**State of this version.** The downloads of `extra-1`, `extra-2` and `extra-3` are pinned to one version with their size and
SHA-256. Only `extra-1` can be installed from here. The downloads of `extra-2` and `extra-3` hold just the part that
computes; the rest comes from an installer of their own that this engine can't check, so install those yourself and give their path in
engine.json. `extra-4` is set up by hand and only listed. The start commands follow the projects' own pages, and neither
they nor the downloads were ever tried with the real programs.

```json
"extra_runtimes": true,
"extra_runtime_paths": {"extra-2": "/home/me/extra/program", "extra-3": "/home/me/other/terminal/serve/server.py"}
```

- **The list.** Each runtime shows its name, version, download size, licence and its requirements, each one `met`,
  `not met` or `not sure` beside what this machine has. It can be picked only when every line is met; otherwise it is
  greyed out with the reason, such as "needs 32 GB of memory, you have 16 GB". What can't be read is `not sure` and never
  counts as met. When a project gives no number for something, the list says so instead of guessing one.
- **What is compared.** Memory and video memory may be up to 6 % below the round number, because a system shows a little
  less than what is fitted. Video memory is that of a card that meets the card requirement. A memory limit set for the
  engine (such as `MemoryMax` in the shipped service) counts instead of the machine's memory, so the running engine
  can show less than the command started from a shell.
- **When the hardware is read.** At the first look after a start, when the cards, the driver, the memory or the number
  of processors change, on "Check again" (`{"action": "check"}`, [api.md](api.md#extra-runtimes)), and before every
  install and pick. On Windows only NVIDIA cards are read
  (another card is `not sure`), and a changed card or driver is only noticed after a start or a new check.
- **The path of your own install** is the program itself, or for `extra-3` its `terminal/serve/server.py`, with its Python
  in `terminal/.venv`. The file must belong to the user the engine runs as, and nobody else may be able to write to it or
  to its folder, or to replace a folder above it, up to the root. The same holds for every program the start needs, which
  may also belong to root: the Python of `extra-3`, the one its `pyvenv.cfg` names, and the interpreter in the first line
  of a script. Links are followed, and every folder they lead through is checked. A folder such as `/tmp`, where others
  can add files but not replace yours, is fine above the program, not as its own folder. On Linux your own private group
  may write (the group with your name or id that nobody else is in, which many systems give every new file): the engine
  accepts it only when it can list every account and no access list is set on the file. Other files the program loads by
  itself, such as its libraries, are not checked. The engine checks this when the list is read, at every pick and at
  every start. A refusal names the folder, with the command that closes it only when it is yours. When it is a
  shared folder or belongs to someone else, move the program to a folder of your own. Restart the engine after changing
  the path. A runtime installed from here is checked the same way.
- **The model's file decides.** `GET /api/extra-runtimes?model=<model>` also greys out every runtime that can't read that
  model's file. `extra-1` reads only its own format, which the engine's store does not hold, so no stored model can use it.
- **The best pick** is one runtime that meets every requirement and can be installed from here, one the engine can start
  before one it can't. When there is none, the list says that the normal runtime stays the best choice.
- **Faster, or not used.** A runtime only gets a model after a comparison on this machine. `extras measure` loads the
  model six times on the normal runtime, as it would load there with its tuning and its guessing, and six times on the
  extra one, by turns, with the same context, and times the same three kinds of text as [`guess-test`](#measuring) by its own
  clock. The extra one must first answer as well as the normal one ([the 40 questions](#the-40-questions)). Then it must be
  10% faster in one kind of text in both measurements, by more than the spread of the runs, with no loss over 3% in another. The two
  need not write the same words, so speeds count the text written, not the tokens a runtime says it wrote. A tie goes to the normal runtime. A model that the normal
  runtime twice fails to start stays on the extra one when that one answers well enough. It unloads idle models, is refused while a model answers, and a request stops it with
  nothing recorded. `extras use` only notes the pick: the model stays on the normal runtime until it is measured.
- **What a comparison counts for.** The model and its file, the card, the driver, both runtimes, the settings, the engine
  version and the context. When one changes, the model goes back to the normal runtime until it is measured again, or, when only the
  card changed, until the model loads on the measured card again. A request with another
  context runs on the normal runtime and changes nothing else. All of this is looked at when the model loads, so a changed driver counts
  from the next load on. While the card or its driver can't be read, the model stays on the normal runtime and the list says so.
- **What counts as a changed extra runtime.** The size or a time (of its content or of its entry in the folder) of any file it runs or loads: its program, script and
  Python, and every program, library and Python file in its folder. For the program of your own install these are the
  files beside it and in the `lib`, `lib64` and `_internal` folders there. Of a program in a folder the system
  shares, such as `/usr/bin`, only the program and what starts it count. Folders that are links are followed once each, except to a folder the system
  shares. Their target must be as closed to others as the runtime itself; when it is not, or a folder can't be read, the model
  runs on the normal runtime and the engine log says why. Folders named `__pycache__` do not count, because they are not used:
  the runtime is started so that Python neither reads nor writes kept bytecode there.
- **Keys without `manage`.** Nothing such a key sends changes what was measured, kept or switched on, neither its options nor a
  runtime that fails while it answers that key or after such an answer was cut short, such as by a client that hung up. After
  a cut answer, no failure counts until a key with `manage` gets a whole answer from the model or the model is loaded again.
  A request that differs from what was measured, or on which the measured
  runtime fails, is answered by the normal one.
- **Installing** needs `"extra_runtimes": true`, asks first with the size and the licence, and takes only the pinned
  version from the project's own releases, checked against the pinned SHA-256. An entry without a pinned version and
  checksum for this machine, or whose download is not the whole program, is shown with the reason but can't be installed.
  A download with another checksum is deleted before anything is unpacked, and what is unpacked is the same open file that was checked. An archive that holds a path outside its
  folder, a name with a NUL, an encrypted file, a link or a device file, or that unpacks to more than 16 GB or more than the disk has free, is refused. The files go to `extra/<id>-<version>` in the runtime
  folder; remove that folder to uninstall it.
- **Starting.** Every start gets a free port, a new random key and only this machine's own address. A key or a settings file
  goes through a file only the engine's user can read, deleted when loading ends; `extra-1` and `extra-2` take the key only
  as an argument, so other users of the machine can see it in the list of processes. The engine log hides it. Before
  the key is sent to the port, a chat with a made-up key must be refused there. The program
  counts as ready when `/v1/models` answers with the key, another address of the machine gets no connection, a request
  without the key is refused and one very short chat is answered. These checks have two minutes together, however slowly
  an answer comes in, and an answer over 16 MiB is refused. Stopping it ends every process it started,
  and so does an engine that is killed: a small shell process beside the runtime sees to it on Linux and macOS, a job object
  on Windows (not tried there yet). A process that leaves the group of its runtime is not caught.
  On Linux and macOS the next runtime starts only when the whole group is gone; after 2 seconds the engine log says that it
  still runs and the start goes on.
- **Variables.** The program gets only a short list of the engine's environment variables: paths, home and temporary
  folders, language, and the ones that pick a graphics card. The engine adds the two that keep Python from using kept bytecode. `HF_TOKEN` and the keys of remote servers are not passed on.
- **Going back.** When an extra runtime does not start, does not answer a first short chat after loading, or stops
  answering during a request, the model goes back to the normal runtime, the request is answered there when no part of
  the answer was sent yet, and the engine log says so once. The list keeps the reason under `went_back`; the model stays
  on the normal runtime until you measure the extra one again. A runtime that hangs while loading is given
  `load_timeout_seconds` first. An error answer to a single request does not count as a failure of the runtime.
- Only plain chat models can use one: no embeddings, no image projector, no adapters. Only chats are answered
  (`/api/chat`, `/api/generate` without `raw` or `suffix`, `/v1/chat/completions`); everything else that needs the
  model's runtime, such as raw prompts, `/v1/completions` or `/tokenize`, answers 501. `model_settings` such as
  `gpu_layers` and `extra_args` are not passed on.

The list is `arty_engine/extra_runtimes.json`. Every requirement there names the page of the official project it comes
from and the day it was read. A download may say what it `lacks`, which keeps it from being installed, or what is left to
do `afterwards`. A download whose `url`, `size_bytes` or `sha256` says `needs pinning` is refused until all
three are filled in. An entry can be started once it has a `launch` with the `binaries` (one per system) inside its folder
and its `arguments`, and if it needs them a `script` and the `settings` the engine writes as JSON. `{model}`, `{name}`,
`{port}`, `{context}`, `{context_k}` (such as `32k`, rounded up) and `{key}` are filled in in both, `{key_file}`,
`{settings_file}` and `{script}` in the arguments. `reads` names the model files it can read.

### The 40 questions

`extras measure` asks both runtimes the same 40 questions once, at temperature 0, and code checks the answers. Every
comparison draws them anew: one of the wordings of each row below, with other numbers, words or places, in an order of its own.
So answers learned by heart don't pass. The rule:

- the normal runtime must get at least 30 of them right. Otherwise nothing is decided or recorded, because the model knows too
  little to compare the two;
- the extra one may miss at most 2 of those the normal one got right;
- no answer of the extra one may be empty, hold broken characters or repeat itself, and its JSON and its tool call must be
  valid. This also holds for the texts that are timed. Only when the normal runtime makes no tool call either may it be missing;
- when the normal runtime can't start the model, the extra one must get at least 30 right itself.

`why` in the answer says how many were right on each side; `questions` has the numbers and what the extra one `lost`. A pair of a
model and a [small one that guesses](#a-small-model-that-guesses-for-a-big-one) is held to the stricter rule: the same answers.

Only the final answer counts: what stands after the thinking, in the last line or in the short lines at the end. For a number it
is the last one there, as digits or up to twelve as a word, with or without a unit, and `12.0` is 12. Another number may only
stand before it when the question holds it, as in `7 + 5 = 12`. For a word, nothing but the answer, words of the question and
small words such as "the answer is" may stand there. Several guesses are wrong, even when the right one is among them.

The first wording of each row, its answer, and how many wordings there are:

| | Question | Right | Wordings |
|---|---|---|---|
| 1 | What is 7 + 5? Answer with the number only. | 12 | 42 |
| 2 | What is 48 + 36? Answer with the number only. | 84 | 722 |
| 3 | What is 90 - 27? Answer with the number only. | 63 | 1540 |
| 4 | What is 6 times 7? Answer with the number only. | 42 | 42 |
| 5 | What is 12 times 9? Answer with the number only. | 108 | 63 |
| 6 | What is 56 divided by 8? Answer with the number only. | 7 | 42 |
| 7 | What is 15 + 15 + 15? Answer with the number only. | 45 | 20 |
| 8 | What is half of 64? Answer with the number only. | 32 | 39 |
| 9 | What is 100 - 1? Answer with the number only. | 99 | 9 |
| 10 | What is 9 times 9? Answer with the number only. | 81 | 10 |
| 11 | What is the capital of France? Answer with one word only. | Paris | 5 |
| 12 | What is the capital of Japan? Answer with one word only. | Tokyo | 5 |
| 13 | How many days are in a week? Answer with the number only. | 7 | 4 |
| 14 | How many legs does a spider have? Answer with the number only. | 8 | 4 |
| 15 | Which planet is called the Red Planet? Answer with one word only. | Mars | 4 |
| 16 | At how many degrees Celsius does water boil at sea level? Answer with the number only. | 100 | 2 |
| 17 | Which month comes after March? Answer with one word only. | April | 5 |
| 18 | What is the opposite of hot? Answer with one word only. | cold | 6 |
| 19 | How many sides does a triangle have? Answer with the number only. | 3 | 5 |
| 20 | What is a young dog called? Answer with one word only. | puppy or pup | 4 |
| 21 | Which day comes after Monday? Answer with one word only. | Tuesday | 5 |
| 22 | What is frozen water called? Answer with one word only. | ice | 3 |
| 23 | Which color do you get when you mix blue and yellow paint? Answer with one word only. | green | 4 |
| 24 | In which country are the pyramids of Giza? Answer with one word only. | Egypt | 4 |
| 25 | Spell the word "recieve" correctly. Answer with one word only. | receive | 3 |
| 26 | Spell the word "freind" correctly. Answer with one word only. | friend | 3 |
| 27 | Spell the word "becuase" correctly. Answer with one word only. | because | 3 |
| 28 | What is the plural of the word "child"? Answer with one word only. | children | 5 |
| 29 | Write the word "cat" backwards. Answer with one word only. | tac | 5 |
| 30 | Which letter comes after B in the alphabet? Answer with the letter only. | C | 5 |
| 31 | Wie heißt die Hauptstadt von Deutschland? Antworte nur mit einem Wort. | Berlin | 5 |
| 32 | Wie viele Tage hat eine Woche? Antworte nur mit der Zahl. | 7 | 3 |
| 33 | Was ist das Gegenteil von "groß"? Antworte nur mit einem Wort. | klein | 4 |
| 34 | Welche Farbe hat Schnee? Antworte nur mit einem Wort. | weiß or weiss | 4 |
| 35 | Quelle est la capitale de l'Italie ? Réponds avec un seul mot. | Rome | 4 |
| 36 | Quel est le contraire du mot "jour" ? Réponds avec un seul mot. | nuit | 4 |
| 37 | Combien font 8 + 3 ? Réponds avec le nombre seulement. | 11 | 42 |
| 38 | Quel jour vient après lundi ? Réponds avec un seul mot. | mardi | 3 |
| 39 | Someone stays in Oslo for 3 days. Answer only with JSON that has the keys "city" and "days". | `{"city": "Oslo", "days": 3}` | 35 |
| 40 | What is the weather in Paris right now? Use the tool. | a call of `get_weather` with the city Paris | 5 |

## Choosing a card for each model

On a machine with more than one graphics card, a model can be kept on one card or split over chosen ones with `gpu` in
its `model_settings`:

```json
"model_settings": {
  "example-model:8b": {"gpu": "GPU-11111111-aaaa-bbbb-cccc-222222222222"},
  "example-model:70b": {"gpu": [
    {"id": "GPU-11111111-aaaa-bbbb-cccc-222222222222", "weight": 22},
    {"id": "GPU-33333333-dddd-eeee-ffff-444444444444", "weight": 10}
  ]}
}
```

- `auto`, the default, leaves the choice to the runtime, exactly as without the setting.
- One card id keeps the whole model on that card. A list of two or more cards splits its layers over them by `weight`,
  a number from 0.001 to 1000000000; only the proportions count.
- `/api/status` lists the cards under `cards`, each with `id`, `name`, `free_mb` and `total_mb`. The id belongs to the
  card and stays the same when cards are added or numbered another way. A card whose driver gives no id has `id: null` and
  can't be chosen.
- `python3 -m arty_engine gpu-layout` (or `GET /api/gpu-layout`) lists the cards and suggests a layout. It works out what
  each installed model needs at its own context size, else at `default_ctx`, and keeps a safety margin on each card's
  total memory. The main model claims its place first, then models with settings, then the rest, largest first. Each goes
  to the card with the least room left that still holds it, and a model too large for any one card is split. It prints the
  settings and the `vram_budget_mb` to put in `engine.json`; it loads and changes nothing itself.
- `vram_budget_mb` counts the models on all cards together, so raise it to what the cards hold together, or models on
  different cards still unload each other.
- When a chosen card is not there, loading the model fails with a message that names the missing id and the cards the
  engine can use. The model never moves to another card by itself, and nothing is unloaded for it.
- When a model is larger than the room its one chosen card can get, the runtime puts the layers that fit on the card and
  keeps the rest in RAM. The card still has to hold what can't move: `load_overhead_mb`, `fit_target_mb`, a draft model
  and an image projector. When it would not even with the loaded models gone, the load fails with the room there is and
  nothing is unloaded. A split, or a layout set by hand, leaves the runtime nothing to fit, so it needs all its room.
- When only busy models are in the way, the load waits for them and unloads nothing meanwhile. A model whose settings or automatic
  context keep part of it in RAM (`gpu_layers`, `cpu_moe` and the like, or `-ngl` in `extra_args`) is not held to this.
- When a card is short of room, only models with memory on that card are unloaded for it. Where the driver does not tell
  how much each process uses (always on `rocm`), the engine goes by its estimates, by the cards a model was launched
  on and by the memory each had free then, and unloads a model only when the load then fits by those numbers. A model
  whose split it can't tell (one with an image projector or on workers, for example) counts in full on
  every card and is unloaded when room is short.
- It works with the `cuda` and `rocm` backends; on another backend a model with a chosen card is refused when it loads. If
  the engine itself runs with `CUDA_VISIBLE_DEVICES` (`cuda`) or `ROCR_VISIBLE_DEVICES` (`rocm`), that variable must list
  card ids, not numbers, and only those cards can be chosen. On `rocm`, `HIP_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES`
  must not be set.
- `devices`, `tensor_split`, `main_gpu` and `rpc: always` can't stand beside a chosen card, nor can `split_mode`, except to
  say [how to split](#how-a-model-is-split-over-cards) over a list of cards. Such a model
  never uses RPC workers. A request's `main_gpu` is ignored for it. A split counts as a layout set by hand, so it gets no
  [automatic context size](#automatic-context-size).
- Older engines refuse to start with `gpu` in `model_settings`; take it out before going back to one.

### Choosing a card from an app

An app can choose the card of a model while the engine runs, with [`POST /api/model-cards`](api.md#the-card-of-a-model), and
so can the command line:

```bash
python3 -m arty_engine model-cards
python3 -m arty_engine model-cards set example-model:8b GPU-11111111-aaaa-bbbb-cccc-222222222222
```

- `set` takes a card id, `auto`, or `file` to go back to the setting in `engine.json`. A split is chosen through the API.
- A choice counts over `gpu` in `engine.json`, also when it is `auto`. The list, `model_cards` in `/api/status`,
  `now_set_by` in `/api/gpu-layout` and the engine log at each load say which one counts.
- It follows the same rules as the setting, together with the model's other settings in `engine.json`, and names only
  cards the engine finds now. When `engine.json` later rules it out (with `main_gpu`, for example), the file counts, and
  `note` and the log say so.
- It counts from the model's next load. A loaded model finishes its answers and stays where it is until then, also for later
  requests, unless one needs another start, such as another context.
- When the chosen card has gone, loading fails with the same message as for the setting, and another can be chosen.
- What was measured on other cards (an [extra runtime](#extra-runtimes), a [pair](#a-small-model-that-guesses-for-a-big-one),
  a [tuning](#tuning-a-model-for-this-machine)) is not used on the new one, as after a change of the setting. It is used
  again when the model loads on the measured card.
- Choices are kept in `state_dir/model-cards.json`; `engine.json` is never written. When that file can't be read, the log
  says so and `engine.json` counts.

### How a model is split over cards

Not tried on two real cards: the choices below are tested with made-up cards and a stand-in runtime only.

A split is by layers unless `split_mode` says `row` or `tensor`, which split inside each layer. For a model it splits,
`gpu-layout` also suggests the kind of split and says why on the same line:

- `tensor`, for quick replies, when the cards are alike (same name and memory) and each has a link at least as fast as
  PCIe 3 x16.
- `layer` in every other case: unlike cards, a slower link, a link whose speed is unknown, or a context above 32768
  tokens, which is for very long prompts.

The link is the highest PCIe generation and the present width the driver reports, on `rocm` the slowest step between
card and computer. Through WSL it is unknown.

Which cache types a split refuses is not known beforehand, so the engine finds out when the runtime starts. When it exits
with `row` or `tensor`, the model is loaded by layers instead, and the engine log and `split_note` in `/api/ps` say so.
Its saved tuning is used there too, but without `expert_split` and `expert_cache` when the log names no refusal, as those
were measured for the other split; when it does not load with the tuning, it is loaded without. So a split that never
starts costs one start more, or two with a saved tuning. With an expert cache that is refused, the split is first tried
again without the cache, which makes it up to two starts more, or up to four with a saved tuning. Fewer automatic slots are
then tried by layers only. On one card all this is done only for a refusal the runtime's log names.

A refusal is kept in `state_dir/refused_splits.json` for that runtime program (its path, size and time), and only for the
part the log names beside the split:

- the cache type: later loads with it go straight to layers, tuning skips it and `gpu-layout` suggests layers;
- the split itself: the same, for models of that architecture;
- the [expert cache](#often-used-experts-on-the-card): the split stays and the model loads without the expert cache.
  `expert_cache_note` in `/api/ps` says so, or `why` under `tuned` when the cache came from a tuning. An expert cache in
  `extra_args` is the exception: the engine does not take arguments out of it, so the model loads by layers with them. That
  is remembered until the engine stops, so the first load costs one start more (two with a saved tuning) and later loads
  with the same `extra_args` none.

A refusal of a cache type or of the expert cache that names a kind of model is kept for models of that architecture only.
A refusal is kept only when its line holds nothing but words the engine knows from refusals. Any other word on that line,
such as one about memory, puts it in doubt, and it counts for this start only: the split is tried again at the next load.
The lines around it, such as one with the path of the model, change nothing. An updated runtime is asked again, and so is
everything an earlier version of the engine saved, as that could name the wrong part. To try a refused part again with the
same runtime, remove the file with the engine stopped.

## Remote models (outside OpenAI-compatible servers)

`remote_models` names servers that speak the OpenAI chat API (`GET <url>/models`, `POST <url>/chat/completions`), such
as another person's model server shared through an app key. Their models appear in `/api/tags` as
`remote/<server>/<model>` (the server's model name in lower case, other characters turned into `-`), and `/api/chat`
and `/api/generate` with that name are forwarded there with `Authorization: Bearer <key>`, streamed or not, with tools,
images (when `vision` is listed) and thinking (when `thinking` is listed). They use no card memory: nothing is loaded,
budgeted or unloaded for them, the trainer controller is not told, and they never show in `/api/ps`. An empty prompt
answers `load` or `unload` straight away.

```json
"remote_models": {
  "remote": {
    "url": "https://models.example.com/v1",
    "key_file": "/srv/ai/arty-engine/secrets/remote.key",
    "capabilities": ["tools"],
    "timeout_seconds": 300
  }
}
```

| Setting | What it does |
|---|---|
| `url` | The server's OpenAI-compatible address, usually ending in `/v1`; `http://` or `https://`, with no user or password in it |
| `key_file` | A file holding only the key. It must be readable by its owner alone (`chmod 600`), or requests are refused with a message saying so |
| `key_env` | Or the name of an environment variable holding the key (one of the two, or neither for a server without keys) |
| `ca_file` | A PEM certificate to trust for a server with its own certificate |
| `models` | The server's model names to list; when left out the engine asks `<url>/models` (at most once a minute, again 15 s after a failure) |
| `capabilities` | Any of `tools`, `vision`, `thinking`; default `["tools"]`. `thinking` also sends the thinking switch the way the engine's own runtime takes it (`chat_template_kwargs`) |
| `timeout_seconds` | How long to wait for the server to start answering, and between streamed pieces; default 300 |

A `key` (or `api_key`, `token`, `secret`) in the config stops the engine at start: the key lives in its file or
variable only. The engine reads it for each request, so a new key needs no restart, and never writes it to its log,
`/api/tags` or `/api/show` (which names the server and the model, not the address). Only the standard sampling options
(`temperature`, `top_p`, `presence_penalty`, `frequency_penalty`, `seed`, `stop`, `num_predict` as `max_tokens`) are
sent; `num_ctx` and the runtime's own options are dropped, since the server decides those. Refusals become readable
errors: a refused key (401) and refused access (403) answer 502 saying so, a rate limit answers 429 with the wait the
server asked for, a model the server doesn't have answers 404, no answer within `timeout_seconds` answers 504, and a
key the server echoes back is replaced by `[key hidden]`.

A server whose ids are `<12 hex connection id>/<model>` (starfire's app keys) gets short names: the connection id is
left out when only one connection offers that model (`remote/starfire/qwen3-14b-q4_k_m`), and two connections offering
the same model get the first 6 hex of their id added (`remote/starfire/same-0123ab`). The full form
(`remote/starfire/<id>-<model>`) is always accepted too, for a name that never changes when a connection is added.

Every remote model in `/api/tags` and `/api/show` carries `available`. The engine checks each server's `<url>/models`
every 60 s (5 s timeout) and logs once when a server goes offline and once when it is back. While a server can't be
reached its last-known models stay listed with `available: false` (a server never reached since the engine started
is left out with a warning), and a server that marks a model `"available": false` in its own list (starfire does for
a connection that is down) makes that model unavailable too. A chat to a model the server answers with 503
`model_unavailable` gets 503 "this model is offline right now". Embeddings, `raw` prompts and `_debug_render_only` answer 400 or 501 for remote models, and names
starting `remote/` are never pulled or deleted.

`tools/write_config.py --remote-models <file>` puts a JSON file of these settings into the installed config;
`tools/host/arty-backend.sh engine-config` passes `ARTY_ENGINE_REMOTE_MODELS` from `site.env` (a path inside the
container) that way.

## Other notes

Pulls from Hugging Face send `HF_TOKEN` from the environment when it is set, for gated repositories. Without it, Hugging Face answers 401 for a repository
that is missing, private or gated, and the engine passes that on as 404; a refused token is a 502.

## Slots, the queue and priority

Each loaded model answers as many requests at once as it has slots (`parallel`, for all models or per model in
`model_settings`; `-np` or `--parallel` in `extra_args` wins). The engine holds the requests beyond that and starts
them as slots come free: `voice` first, then `chat` (the default), then `background`, and by arrival inside each
([the `priority` field](api.md#priority-and-waiting)). No background request starts while a voice or chat request
waits, for any model. A request that has waited `background_wait_seconds` moves up one step, and another step after
the same time again, so a stream of more urgent requests can't hold one back for ever. When `queue_limit` requests
are waiting, the next one is told so at once (429) and changes nothing for the others. A voice or chat request counts
only the voice and chat requests that wait, a background request counts all of them, so background work never gets a
more urgent request refused and at most twice `queue_limit` requests wait.

Only the owner and the callers in `voice_callers` may claim `voice`: a request sent with `Authorization: Bearer <key>`,
where the key is the one in `owner_key_file`, or one that comes straight from a named address. A request with a header
that proxies add doesn't count as coming from the address. The `voice` of anyone else counts as `background`, so with
neither setting nobody has `voice`.

A model change still waits until the running answers are done. While another model waits to be loaded, at most 4
more waiting requests of the loaded model start ahead of it.

With `stop_background_for_urgent`, a voice or chat request that finds the slots full, one of them held by a
background answer, stops that answer ([what the caller sees](api.md#priority-and-waiting)). The newest background
answer goes first. A background request that has moved up a step is not stopped. Embeddings and reranking are never
stopped. An answer is stopped between two pieces of text, so while the runtime is still reading a long prompt of a
streamed answer the stop takes effect at the first piece.

### Guests

A guest is a background request that asks for [`carry_on`](api.md#answers-that-carry-on), or any request through the
guests' door. Guests get what nobody else needs:

- Every other request goes first, background work too. One that finds the slots full stops the guest's answer, whatever
  `stop_background_for_urgent` says, also while the runtime still reads the guest's prompt. A guest starts or goes on
  once nobody else has waited or finished for a second, so a chat with short pauses is not made to wait between its
  requests. An unload (`keep_alive` 0) stops guests too, and so does a request that only loads a model, when it needs
  the room. None starts for 10 seconds after either.
- A waiting guest keeps no model loaded that other work wants to replace, and a guest whose own model isn't loaded waits
  until nobody else is being answered.
- The stopped answer keeps its text and goes on from there by itself. It is ahead of guests that have not begun yet.
  The runtime keeps the prompt cache as it does for any request (`cache_ram_mb`), so usually only a little is read again.
- A guest never moves up a step, so `background_wait_seconds` does not count for it. Instead it gives up: when it has
  waited `carry_on_wait_seconds` in all, its answer ends with an error (503) that says so. After an hour of steady use
  by the owner, with the default, a guest has therefore got an error and not a turn; the owner has not waited for it.

With more than one slot, a guest runs beside other requests as long as a slot is free.

### The guests' door

`guests` opens a second address for programs of other people. It serves `GET /v1/models` and
`POST /v1/chat/completions` and nothing else:

```json
"guests": {"listen": "127.0.0.1:11439", "models": ["qwen3:14b"], "key_file": "/srv/ai/arty-engine/guests.key"}
```

| Setting | Default | Meaning |
|---|---|---|
| `listen` | needed | Address and port of the door, not those of `listen` |
| `models` | needed | The installed models guests may use; no others are listed or named. A model that isn't loaded makes the engine swap, so name the one that is loaded anyway |
| `key_file` or `key_env` | one is needed | A file with the guests' key, readable by its owner alone (`chmod 600`), or a variable with it. At least 16 characters. The file is read for every request, so a new key counts at once. A key in the config itself is refused |
| `max_body_bytes` | `1048576` | Largest request |
| `max_tokens` | `4096` | Longest answer, thinking included; a request for more gets this much |
| `max_per_caller` | `4` | Requests from one address at the same time, waiting ones included |
| `max_requests` | `8` | Requests of all guests at the same time |
| `max_seconds` | `870` | Longest time for an answer, waiting included; after it the answer ends with a 503 |

A request through the door is always a guest, whatever it claims. The engine builds the request anew from the fields it
knows and answers 400 to the others, such as grammars, slots, cache settings, files and pictures. Guests get plain chat:
no tools and no schema for the answer (`response_format` takes `text` and `json_object`), because checking those costs
time that belongs to the owner. The answer holds the text, the thinking and the three token counts, without timings, and
errors in general words only.
Instructions that belong to a model itself go to guests' requests too, so name no model whose instructions are private.
[Security notes](security.md#the-guests-door) says what the door does not protect against. If the door can't open, for
want of a key or because the port is taken, the engine logs it and runs without; `/api/status` says why, and
`--check-config` looks at the key.

`"parallel": "auto"` picks the slots when a model loads: as many as fit in the free memory with the engine's own
memory estimate, at most 4, each with the context one slot would have had (the runtime is given that context times
the slots). Loaded models are not unloaded to make room for extra slots. When the runtime exits while it loads with
them, the engine tries 2 slots and then 1, and `slots_note` says which number loaded. It takes one slot when free memory can't be
read, for embedding models, when the model guesses ahead (`speculative`, or [`guess_ahead`](#guessing-ahead) that is on),
when the model is spread over `rpc_workers`,
when the file doesn't give the attention shape, and when `extra_args` set the slots, the context or the guessing by
hand. `/api/ps` and `/api/status` show `slots` and, for `auto`, `slots_note` with the reason. The automatic context
size is worked out for one slot first, so with no context set it usually leaves room for only one.

## Automatic context size

A model's context size is, in order: the request's `num_ctx` (origin `request`), the model's `ctx` setting (`setting`),
the `num_ctx` in the model's own parameters (`model`), then the automatic size (`auto`). `max_ctx` caps whichever
wins and the model's trained length caps it again. Embedding models keep the trained length (origin `model`).

Automatic sizing only fills a gap. It is not used, and the origin is `default` with `default_ctx` as the size, when:

- the config file names `default_ctx` and does not say `auto_ctx: true` (the shipped `deploy/engine.json` does, so it keeps its 24576);
- `auto_ctx` is `false`;
- the model's layout is set by hand: `gpu_layers`, `tensor_split`, `tensor_overrides`, `cpu_moe`, `cpu_moe_layers`,
  `kv_offload`, `fit: false`, a `gpu` split over cards, or a request that sets `num_gpu` above 0 (a fixed layout was tuned for one size);
- the free memory cannot be read, or the model file does not say what its attention looks like;
- the model needs more than what is free even for `default_ctx` (the runtime then fits what it can, as it always did).

`context_note` in `/api/ps` says which of these applied.

The automatic size is the largest multiple of 256 tokens whose cache and buffers fit next to the weights, and it is never
used when it is smaller than `default_ctx`:

1. Free memory is read per card (`nvidia-smi`, `amd-smi`, `rocm-smi` or sysfs) and as available RAM from `/proc/meminfo`,
   lowered to the room left under the limit of the engine's own cgroup, or of any cgroup above it (versions 1 and 2, so a
   service's `MemoryMax` counts). Cards hidden by `CUDA_VISIBLE_DEVICES` (or
   `HIP_VISIBLE_DEVICES`), left out of `devices`, or not the `main_gpu` under `split_mode: none` are not counted.
   On a Mac `vm_stat` and `sysctl` are read, and on Apple Silicon the card and the RAM are one memory that is counted once
   ([how](macos.md#memory-on-apple-silicon)).
2. Each card keeps a safety margin of 10 percent of its free memory, at least 512 MiB, and each card takes
   `load_overhead_mb` off. The usable total is the sum over cards, capped at `vram_budget_mb` less the models already
   loaded, with the overhead taken off after the cap. Idle models are not counted as free; when only an unloaded idle
   model leaves room for `default_ctx`, `default_ctx` is used and loading evicts it as it always did.
3. The weights are the model file, projector and draft model, less any per-layer embedding tensors (those stay in the
   memory-mapped file and are not placed on the cards).
4. The cache is sized by `kv_cache_mb` for the `kv_cache_type`: layers with a sliding window keep only the window
   (`sliding_window` plus the micro-batch, rounded up to 256, for each parallel slot), layers without attention (hybrid
   and recurrent models, a zero in `head_count_kv`, all but every `full_attention_interval` layer) keep nothing, and a
   draft model's cache counts at the same context. The attention buffer that grows with the context is added: 2 bytes
   per token and micro-batch row with `flash_attn: on`, `4 x heads` when it is off or `auto` with an unquantized (`f16`, `bf16`, `f32`) cache;
   `auto` counts as on only when both the key and value cache types are quantized (`-ctk`, `-ctv`, `--cache-type-k` and
   `--cache-type-v` in `extra_args` override `kv_cache_type`), since the runtime requires flash attention for a quantized cache. A model with a projector sets 512 MiB aside for the vision encoder.
5. If that fits on the cards it is used. A dense model is never traded layers for context: if the cards leave less than
   `default_ctx`, `default_ctx` is used and the runtime fits what it can. Only a mixture of experts model whose cache and
   non-expert weights fit on the cards may put its expert tensors in half of the available RAM (after its margin), and
   then the size is `gpu+ram`. A CPU-only load uses half of the available RAM alone.

`nvidia-smi` lists cards in PCI order, while CUDA numbers them fastest first, so the engine does not assume the two agree
and leaves the runtime's environment alone. A `CUDA_VISIBLE_DEVICES` made of `GPU-` ids (upper case, each card once) is
matched to the cards exactly; a repeated card or any other spelling means `default_ctx`. A numeric list ends at its first invalid index, as CUDA
does, and a list left with no cards means `default_ctx` too. When some of the cards are picked
by index, `devices` or `main_gpu`, the size is worked out from the cards with the least free memory, unless every card
has the same name and size.

A model already loaded with an automatic size, or at `default_ctx` because the automatic size did not fit, keeps it, so a
second request with no `num_ctx` reuses the runner. Only a request that needs a new size waits for a model that is
loading to finish, so it never reads memory that a load is still filling. Memory is read before the pool is locked. If the held model was unloaded in the meantime, the size is worked out again.
A model sized automatically may take all of the free memory and budget, so two models that must stay loaded together
need a `ctx` setting each.

`/api/ps` shows `context_origin`, `context_free_mb` (the free memory the size was worked out from, `null` when it was not),
`context_placement` (`gpu`, `gpu+ram` or `ram`) and `context_note` next to `context_length`.

Worked example, a dense 8192 MiB model with 40 layers, 8 KV heads and 128 key and value length (81920 bytes per token with
an f16 cache; 1.0625 bytes per element with q8_0), on a card with 12000 MiB free and `load_overhead_mb` 100 (mask term
`4 x 40` bytes per token without flash attention):

- the card's usable memory is 12000 - 1200 - 100 = 10700 MiB with a 100 MiB overhead, and the weights take 8192;
- the rest, 2508 MiB, is divided by the cost per token (cache plus mask), which gives 15360 tokens after rounding down to
  256, so the size is 15360 (`gpu`). With `flash_attn: on` it is 29696.

A dense 20000 MiB model on that card does not fit, so `default_ctx` is used and the runtime offloads what it can.

For a mixture of experts model of 20000 MiB whose expert tensors are 18000 MiB, with 64000 MiB of RAM available, the cache
and the 2000 MiB of other weights must sit on the 10100 MiB card, so the cache is at most 8100 MiB and the size is 63232
(`gpu+ram`) for 49152 bytes of cache per token.

Known limits: the memory a hybrid model keeps per sequence (a few hundred MiB) comes out of the safety margin and is not
sized; the sliding-window pattern of architectures not in the engine's table (`gemma2`, `gemma3`, `gemma3n`, `gpt-oss`,
`cohere2`) is treated as full attention, which over-sizes their cache; multi-head latent attention models are sized as if
they kept a value cache; and the free memory of RPC workers is not read.
