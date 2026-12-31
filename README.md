<div align="center">

<img src="docs/arty-engine-banner.png" alt="ArtyEngine: Arty's own model server, with a terminal showing a model list and a chat request answered by qwen3:14b over its HTTP API" width="100%">

# ArtyEngine

**Arty's own model engine. It serves models from its own store, keeps them inside a VRAM budget, pulls new ones
from Hugging Face and runs speculative decoding, behind one HTTP API.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/dependencies-standard%20library-brightgreen?style=flat-square)](#install)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue?style=flat-square)](LICENSE)

</div>

---

## Contents

- [What it is](#what-it-is)
- [Requirements](#requirements)
- [Install](#install) (quick start)
- [Configuration](#configuration)
- [The engine's HTTP API](#the-engines-http-api)
- [Stores in the older layout](#stores-in-the-older-layout)
- [AMD GPUs](#amd-gpus)
- [How Arty uses it](#how-arty-uses-it)
- [Development](#development) and [License](#license)

| Page | What is in it |
|---|---|
| [docs/any-program.md](docs/any-program.md) | Use it with any program: from nothing to a first answer, the `/v1` routes, the key, what differs |
| [docs/install.md](docs/install.md) | The full install, running in a terminal, upgrading from before 14 Nov 2026 |
| [docs/configuration.md](docs/configuration.md) | Every `engine.json` key, the shipped config, how the GPU backend is chosen |
| [docs/api.md](docs/api.md) | Every endpoint, unreadable models, leaked thinking, pulls and `source`, making models |
| [docs/parity.md](docs/parity.md) | What the engine covers of the common `/api` and `/v1` local-model protocols, and what it leaves out |
| [docs/rpc.md](docs/rpc.md) | Spreading a model over another machine's GPU, per-model layer placement, the worker on Linux and Windows |
| [docs/security.md](docs/security.md) | Loopback, `Origin` and `Host` checks, proxies |
| [docs/store-migration.md](docs/store-migration.md) | Converting and undoing a store in the older layout, unused blobs |
| [docs/macos.md](docs/macos.md) | macOS: building the runtime, memory on Apple Silicon, the launchd agent (not tried on a Mac yet) |
| [docs/amd.md](docs/amd.md) | AMD setup: ROCm, Vulkan, supported cards, container devices |
| [docs/amd-check.md](docs/amd-check.md) | The check to run on a machine with an AMD card |
| [docs/arty-integration.md](docs/arty-integration.md) | `arty-backend.sh`, `site.env`, the drop-ins Arty uses |
| [docs/bench.md](docs/bench.md) | The bench helpers and `bench/bench.py` |
| [docs/bench-session.md](docs/bench-session.md) | All measurements that need the card in one planned session |
| [docs/tested-on.md](docs/tested-on.md) | The longest useful prompt per model, from real runs |

---

## What it is

ArtyEngine is a model server that works on its own, for any program that talks to an OpenAI-style server
([Use it with any program](docs/any-program.md)). Nothing else has to be installed for it.

It is also the server of Arty, a self-hosted assistant, which is optional: Arty's brain, its tool hub and its web chat
send every model request to it, through the engine's HTTP API (`/api/chat`, `/api/generate`, `/api/embed` and the rest,
listed in [docs/api.md](docs/api.md)).

**Who it is for.** People who run Arty, and self-hosters who want a model server for one GPU that is
Python standard library only (see [License](#license)).

**Version.** 1.0.0, as `GET /api/version` reports it. One command makes the files of a release of the engine itself
([docs/install.md](docs/install.md#making-a-release-of-the-engine)); the model runtime is published apart, as release
`runtime-b12110`.

- **Its own model store.** Every model has one manifest in the store's `catalog` folder, naming its weights and
  extras (projector, template, parameters, system prompt, license) by sha256; the files themselves sit once each in
  `blobs`. Models keep short names such as `qwen3-8b-q4km`, and pulled ones get a short name and a label read from their file;
  the name they were pulled by keeps answering, and a model with words outside its base family is listed as restricted.
- **One runtime process per model.** For each loaded model the engine starts a prebuilt model runtime (see
  [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES)) on a local port, so a crash takes down one model, not the server. The
  runtime is downloaded from ArtyEngine's own releases and never copied into this repository.
- **A second runtime for some models.** A model can name another installed runtime in its settings, such as
  `runtime-b12232-ptq` for models in the PTQ1_0 format, while every other model stays on the default one. `/api/ps`
  shows which runtime each loaded model runs on ([docs/configuration.md](docs/configuration.md#a-second-runtime-for-some-models)).
- **Extra runtimes, off by default.** `python3 -m arty_engine extras` lists other projects' runtimes with what each one
  needs, what this machine has and the reason when it cannot be picked. One is only downloaded after you agree to its
  size and licence and checked against a pinned SHA-256. A model runs on one only while it is measured faster on this
  machine, and goes back to the normal one when it fails
  ([docs/configuration.md](docs/configuration.md#extra-runtimes)).
- **VRAM budget swapping.** Before a model loads, the engine estimates what it needs (weights, KV cache, overhead)
  and unloads the least recently used idle models until it fits `vram_budget_mb` and the card's free memory.
  A model loaded on the CPU (`num_gpu: 0`) needs none of it, so it never unloads or waits for another model.
  `keep_alive` says how long a model stays loaded.
- **Warm main model and load times.** `main_model` is loaded at start and brought back after a crash, without ever
  unloading another model for it. A load test the owner starts times the runtime's load modes and remembers the fastest
  per model file, disk and runtime ([docs/configuration.md](docs/configuration.md#load-modes-and-load-times)).
- **Tuning per machine and model.** `python3 -m arty_engine tune <model>` tries a few layer splits, batch sizes, thread
  counts, cache types and guessing ahead within a time limit and the free memory, and later launches use the fastest.
  It only runs when the owner starts it, and a value set by hand always wins
  ([docs/configuration.md](docs/configuration.md#tuning-a-model-for-this-machine)).
- **The fixed prompt on disk.** For a model with `prompt_on_disk`, the long setup a program marks in its requests is saved
  once in its processed form and put back after a load, instead of being read again. Off by default, and nothing that is
  not marked is saved ([docs/configuration.md](docs/configuration.md#the-fixed-prompt-on-disk)).
- **Hugging Face pulls.** `hf.co/<owner>/<repo>:<quant>` picks the matching GGUF (and a vision projector when the
  repository has one, F16 first), checks its sha256, resumes partial downloads and keeps to a bandwidth cap. Short names listed
  in the config's `short_names_file` are pulled from the Hugging Face file it names for them and keep the short name. Pulled models go into the engine's own store. Hugging Face is the only
  source.
- **Which file to pull.** `python3 -m arty_engine formats hf.co/<owner>/<repo>` (or `POST /api/formats`) names the
  quantisation that suits this machine's card or processor, its quality cost, and a smaller and a better one
  ([docs/api.md](docs/api.md#which-file-to-pull)).
- **A card for each model.** With more than one card, a model can stay on one chosen card or be split over several, and
  `python3 -m arty_engine gpu-layout` suggests a layout
  ([docs/configuration.md](docs/configuration.md#choosing-a-card-for-each-model)).
- **Speculative decoding.** Per model: a small draft model or n-gram speculation (`spec_type`, for example
  `ngram-mod`), which needs no draft model at all. `guess-test` measures which type helps a model, also with the
  prediction layers some model files carry or with `--draft` a small model, and a pair that wins is used from then on.
- **Answers the way Arty expects.** Thinking comes back as `message.thinking`, tool call arguments come back as
  objects, tool definitions are written into the prompt compactly, and `/api/generate` with an empty prompt loads or
  unloads a model.
- **API keys.** Named keys with their own limits and models, stored as hashes. Off by default
  ([docs/configuration.md](docs/configuration.md#api-keys)).
- **Other machines' GPUs.** A model too big for the card can be spread over RPC workers on the network, which the
  engine health-checks before every load and falls back from at once ([docs/rpc.md](docs/rpc.md)).
- **Optional trainer hand-off.** With `trainer_url` set, the engine tells a GPU-sharing controller `/busy` before a
  request and `/done` after it, so something else (such as a training job) can use the card while the engine is idle.

The engine is Python standard library only. It reads the card's free memory with `nvidia-smi` on an NVIDIA card, and
with `amd-smi`, `rocm-smi` or the amdgpu driver's own files on an AMD card ([one card tested](#amd-gpus)), and with
`vm_stat` and `sysctl` on a Mac.

---

## Requirements

- **Linux with an NVIDIA GPU**, with `nvidia-smi` on the `PATH`. Built and tested on an RTX 3060 (12 GB) in a Debian 13
  container. One AMD card has been tested so far; see [AMD GPUs](#amd-gpus). macOS (Apple Silicon with Metal, Intel on the
  processor) is written but not tried on a Mac, and has no published runtime yet; see [macOS](docs/macos.md).
- **Python 3.10 or newer.** No packages to install. The tests need `pytest`; packaging Windows runtime builds needs
  `lief` (`pip install lief`).
- **The model runtime**, a prebuilt release for your GPU (see [Install](#install)). It needs the system's OpenMP library,
  `libgomp.so.1`, which a small system may lack (on Debian and Ubuntu `sudo apt install libgomp1`). If the CUDA runtime
  libraries it needs (`libcudart`, `libcublas`) are not on the system, put them in a folder and list it in `library_path`.

---

## Install

To try it without a root account, in a folder of your own, follow [Use it with any program](docs/any-program.md).

The defaults expect everything under `/srv/ai/arty-engine`, with the models in `/srv/ai/arty-engine/models`, the
layout Arty uses. Any other folders work; set them in the config. The full walk-through is in
[docs/install.md](docs/install.md).

1. Copy this repository to `/srv/ai/arty-engine/src`.
2. In that folder, install the model runtime from ArtyEngine's own releases (release `runtime-b12110`, tested with the
   CUDA 12.8 build; `linux-x64` is the one for the processor only):
   `sudo python3 -m arty_engine runtime install --platform linux-cuda-12.8-x64`. It checks the zip's SHA-256,
   unpacks it under `/srv/ai/arty-engine/runtime/` and points the `server` and `worker` links there
   ([docs/install.md](docs/install.md#the-model-runtime)).
3. Copy `deploy/engine.json` to `/srv/ai/arty-engine/engine.json` and set at least `vram_budget_mb` to a little under
   your card's memory.
4. Install `deploy/arty-engine.service`, then check the engine answers:

```bash
sudo systemctl enable --now arty-engine
curl -s --retry 5 --retry-connrefused localhost:11438/api/version
curl -s localhost:11438/api/tags
```

5. Get a model and ask it something ([Use it with any program](docs/any-program.md)). When something is missing,
   `python3 -m arty_engine check --config /srv/ai/arty-engine/engine.json` says what, in plain words.

The engine listens on `127.0.0.1:11438` and has no authentication of its own. Keep it on loopback, or put a reverse
proxy with authentication in front of it; see [docs/security.md](docs/security.md).

A second runtime goes beside the default one with `--release` (`sudo python3 -m arty_engine runtime install --release
runtime-b12232-ptq --platform linux-cuda-12.8-x64`, once that release is published); it never moves the `server` and
`worker` links ([docs/install.md](docs/install.md#a-second-runtime-beside-the-default-one)).

Upgrading an install from before 14 Nov 2026: [docs/install.md](docs/install.md#upgrading-an-install-from-before-14-nov-2026).

---

## Configuration

`engine.json` is a JSON object. Every key is optional; an unknown key stops the engine with an error. Start with
`vram_budget_mb`. All keys, their defaults, the shipped config and how `gpu_backend` `auto` chooses are in
[docs/configuration.md](docs/configuration.md).

---

## The engine's HTTP API

| Endpoint | In the engine |
|---|---|
| `GET /api/version`, `GET /api/tags`, `GET /api/ps` | Version, models in the store, loaded models with context (and where it came from) and VRAM |
| `POST /api/chat`, `POST /api/generate` | Streamed or not; tools, `think`, `format`, images, `keep_alive`, `num_ctx`, `num_gpu: 0` |
| `POST /api/embed`, `POST /api/embeddings` | Embeddings |
| `POST /api/show`, `POST /api/pull`, `DELETE /api/delete` | Model details; Hugging Face pulls; deletes from the engine's own store |
| `POST /api/formats` | Which quantisation of a model suits this machine |
| `POST /api/suggest` | Which model the engine knows suits this machine |
| `POST /api/create`, `/api/copy`, `/api/blobs/<digest>` | Models made from a recipe, a model or sent files; second names; blob uploads |
| `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/rerank` | The OpenAI-style protocol, streamed as server-sent events |
| `/tokenize`, `/detokenize`, `/apply-template`, `/infill`, `/props`, `/slots`, `/metrics`, `/lora-adapters` | The model runtime's own routes, per model |
| `GET /api/workers`, `GET /api/status` | RPC workers and the engine's state, with load and swap times, and GPU readings with `?gpu=true` |
| `GET /api/gpu-layout` | The graphics cards and a suggested card for each model |
| `GET /api/model-cards`, `POST /api/model-cards` | The [card each model runs on](docs/configuration.md#choosing-a-card-from-an-app); chosen from the engine's own machine only |
| `GET /api/logs` | The engine's or a model runtime's log, live with `?follow=true` |
| `GET /api/extra-runtimes`, `POST /api/extra-runtimes` | The [extra runtimes](docs/configuration.md#extra-runtimes) and whether this machine can run them; changed from the engine's own machine only |
| `POST /api/load-test` | Times a model's load modes, from the engine's own machine only |
| `POST /api/guess-test` | Measures whether [guessing ahead](docs/configuration.md#guessing-ahead) helps a model, from the engine's own machine only |
| `POST /api/tune` | Tries launch settings for a model and saves the fastest, from the engine's own machine only |
| `POST /api/push` | **501** |

Every answer carries `Server: arty-engine/<version>`. All endpoints, the cases that answer 501, 404 or 409, how leaked
thinking is handled and how pulls work are in [docs/api.md](docs/api.md).

---

## Stores in the older layout

Earlier versions kept manifests in `manifests` and `manifests-v2` folders beside `blobs`. The engine no longer reads
those; `tools/migrate_store.py` converts such a store in place, with the engine stopped:

```bash
python3 tools/migrate_store.py plan --store /srv/ai/arty-engine/models
python3 tools/migrate_store.py migrate --store /srv/ai/arty-engine/models --backup /srv/ai/arty-engine/store-layout-backup
python3 tools/migrate_store.py undo --store /srv/ai/arty-engine/models --backup /srv/ai/arty-engine/store-layout-backup
```

What each command does, its refusals, and `tools/unused_blobs.py` are in [docs/store-migration.md](docs/store-migration.md).

---

## AMD GPUs

**One AMD card has been tested**: a Radeon RX 7900 XTX through WSL, with the ROCm build. Everything else is tested only
against fakes, so treat it as a starting point; `tools/amd-check.sh` ([docs/amd-check.md](docs/amd-check.md)) checks it on a
machine that has one. The setup, supported cards and container devices are in [docs/amd.md](docs/amd.md).

**Which runtime build.** The ROCm and Vulkan builds of the same runtime release as the CUDA one (`runtime-b12110`),
from ArtyEngine's own releases, each unpacked into a folder of its own (`python3 -m arty_engine runtime install --platform
linux-rocm-10.0-x64` or `linux-vulkan-x64`):

- ROCm: https://github.com/drew-codes-things/ArtyEngine/releases/download/runtime-b12110/arty-runtime-linux-rocm-10.0-x64.zip
- Vulkan: https://github.com/drew-codes-things/ArtyEngine/releases/download/runtime-b12110/arty-runtime-linux-vulkan-x64.zip

Their SHA-256 digests are pinned in `arty_engine/runtime_release.json` and listed in the release's `SHA256SUMS`.

The build carries GPU code for gfx908, gfx90a, gfx942, gfx950, gfx1010 to gfx1012,
gfx1030 to gfx1036, gfx1100 to gfx1103, gfx1150 to gfx1152, gfx1200 and gfx1201.

---

## How Arty uses it

This part is optional and only for people who run Arty.

Arty's brain, its tool hub and its web chat send their model requests to `ARTY_ENGINE_URL`
(`http://127.0.0.1:11438`). On a Proxmox install, `tools/host/arty-backend.sh` sets this up from the host. The drop-ins,
the `site.env` settings and the bench helpers are in [docs/arty-integration.md](docs/arty-integration.md) and
[docs/bench.md](docs/bench.md).

---

## Development

```bash
python3 -m pytest -q tests
```

The tests run without a GPU or models: they build small GGUF files and fake stores, start a fake model runtime, and
replay answers recorded from real runs (`tests/fixtures/`).

---

## License

[Apache License 2.0](LICENSE). In short: you may use, change and pass on the engine for any purpose, also a commercial one,
as long as you keep the licence and [NOTICE](NOTICE) with it and say what you changed. It comes as is, without warranty.
The parts of others keep their own licences: see [NOTICE](NOTICE), and [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES) for the
model runtime the engine starts, which is MIT licensed.
