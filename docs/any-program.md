# Use it with any program

ArtyEngine works on its own. Any program that can talk to an OpenAI-style server can use it: give the program the
engine's address, any text as the key (as long as you have set no keys), and the name of a model. Nothing else has to be
installed or running.

| What the program asks for | What to give it |
|---|---|
| Base URL, API base, endpoint | `http://127.0.0.1:11438/v1` |
| API key | Any text, such as `none`, until you set keys ([why](#the-key)) |
| Model | A name from `GET /v1/models` |

## From nothing to a first answer

This keeps everything in `~/arty-engine` and needs no root account. For a service under `/srv/ai/arty-engine`, follow
[install.md](install.md) instead. Run every command from the folder that holds this repository. The commands need
Python 3.10 or newer and `curl`, and the model runtime needs the OpenMP library. On Debian and Ubuntu:

```bash
sudo apt install python3 curl libgomp1
```

**Step 1.** Install the model runtime for your machine: `linux-x64` (processor only), `linux-cuda-12.8-x64` (NVIDIA) or
another one of [the platforms](install.md#the-model-runtime). On an AMD card these steps run the
models on the processor. To use the card, also install `linux-vulkan-x64` into a folder of its own and name its `server`
in `runtimes.vulkan`, or the ROCm build in `runtimes.rocm`; [amd.md](amd.md) has the settings, what else each build
needs and which cards it is for. One AMD card has been tried so far.

```bash
python3 -m arty_engine runtime install --platform linux-x64 --dir ~/arty-engine/runtime
```

**Step 2.** Write the settings. Set `vram_budget_mb` to a little under your card's memory; without a card it is not used.
A CUDA runtime also needs the folder of NVIDIA's CUDA libraries in `library_path`, when they are not on the system.

```bash
cat > ~/arty-engine/engine.json <<EOF
{
  "store": "$HOME/arty-engine/models",
  "state_dir": "$HOME/arty-engine/state",
  "runner_binary": "$HOME/arty-engine/runtime/server",
  "library_path": [],
  "vram_budget_mb": 11500
}
EOF
```

**Step 3.** Start the engine, and leave it running:

```bash
python3 -m arty_engine --config ~/arty-engine/engine.json
```

**Step 4.** In a second terminal, get a model. From Hugging Face, with the names of a repository that holds GGUF files:

```bash
curl -s http://127.0.0.1:11438/api/pull -d '{"model": "hf.co/<owner>/<repo>:Q4_K_M"}'
```

Or from a GGUF file you already have, here `model.gguf`, under the name `my-model`:

```bash
digest="sha256:$(sha256sum model.gguf | cut -d' ' -f1)"
curl -s -X POST -T model.gguf "http://127.0.0.1:11438/api/blobs/$digest"
curl -s http://127.0.0.1:11438/api/create -d "{\"model\": \"my-model\", \"files\": {\"model.gguf\": \"$digest\"}}"
```

**Step 5.** Ask what is still missing. The last line is `ready` when nothing is:

```bash
python3 -m arty_engine check --config ~/arty-engine/engine.json
```

**Step 6.** See the model's name, and ask it something:

```bash
curl -s http://127.0.0.1:11438/v1/models
curl -s http://127.0.0.1:11438/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer none" \
  -d '{"model": "my-model", "messages": [{"role": "user", "content": "Hello"}]}'
```

With `"stream": true` in the body (and `curl -N`) the answer comes piece by piece, as server-sent events that end
with `data: [DONE]`.

## Stopping and removing it

Press Ctrl+C in the terminal the engine runs in. It unloads its models and ends. Everything it wrote is in one folder, the
models too, so this removes all of it:

```bash
rm -r ~/arty-engine
```

## What `check` tells you

`python3 -m arty_engine check` starts no model, downloads and changes nothing. It starts the runtime once, only to ask for
its version, and takes the engine's address for a moment when it is free. It prints a line for the settings, the runtime, the
folders it cannot write to, the models and the address. Each line starts with `ok`, `missing` or `note`; a `missing`
line says what to do, and a `note` does not stop the engine. It exits 0 when nothing is missing and 1 otherwise. Give it the
same `--config` as the engine, and run it as the same account.

## The routes

| Route | What it does |
|---|---|
| `GET /v1/models`, `GET /v1/models/<name>` | The models in the store |
| `POST /v1/chat/completions` | Chats, whole or streamed, with tools and pictures when the model takes them |
| `POST /v1/completions` | Continues a text |
| `POST /v1/embeddings` | Embeddings, from an embedding model only |
| `POST /v1/rerank` | Reranking, from a reranking model only |
| `POST /v1/responses`, `POST /v1/messages` | Passed to the runtime as they are |

Programs that speak the common `/api` local-model protocol use `http://127.0.0.1:11438` without `/v1`. All routes are in
[api.md](api.md), and [parity.md](parity.md) lists what is covered.

## The key

As it comes, the engine asks for no key and does not check the one a program sends, so any text works. That is safe only
because it listens on this machine alone. Before you let other machines reach it, set keys, one for each program:
`python3 -m arty_engine key <name>` makes one and says what to add to the settings
([configuration.md](configuration.md#api-keys)). From then on every request needs a valid key, also from this machine.
What else to think of is in [security.md](security.md).

## What differs from the usual interface

- **Models load when they are asked for.** The first answer waits until the model is in memory, so give the program a
  long timeout. A model leaves memory after `default_keep_alive` (5 minutes); a request may carry its own `keep_alive`.
- **Names.** `/v1/models` lists names with their tag, such as `my-model:latest`; `my-model` works too. A name that is not
  installed answers 404, and no other model takes its place.
- **More fields.** `keep_alive`, `priority` and the runtime's own fields, such as `grammar`, may be sent
  beside the usual ones.
- **Not there.** Audio, images made by a model, files, batches, fine-tuning and `/v1/realtime` answer 404.
- **Web pages.** The engine sends no CORS headers, so a page in a browser cannot read its answers directly; the page's own
  server has to ask. A request that names another web page in `Origin` answers 403 unless `allowed_origins` lists it.
- **Containers and other names.** While the engine listens on this machine only, a request for any other host name answers
  403 until `allowed_hosts` lists the name.

## With Arty

The engine is also the model server of Arty, a self-hosted assistant. That link is optional: the engine never calls Arty,
and needs none of its settings. [arty-integration.md](arty-integration.md) is only for people who run both.
