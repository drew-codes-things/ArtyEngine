# Installing ArtyEngine

The short version is in the [README](../README.md#install). This page is the whole walk-through on Linux; for a Mac, see
[macos.md](macos.md).

The defaults expect everything under `/srv/ai/arty-engine`, with the models in `/srv/ai/arty-engine/models`, the
layout Arty uses. Any other folders work; set them in the config.

```bash
sudo mkdir -p /srv/ai/arty-engine/runtime
sudo cp -r . /srv/ai/arty-engine/src
```

## The model runtime

The engine starts a prebuilt model runtime for each model. It needs the system's OpenMP library (on Debian and Ubuntu
`sudo apt install libgomp1`). ArtyEngine publishes it as zips on its own GitHub
releases (release `runtime-b12110`, tested with the CUDA 12.8 build), one per platform, each holding
`arty-runtime-server`, `arty-runtime-worker` (the RPC worker), their libraries, the runtime's `LICENSE` and
[THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES):

```bash
cd /srv/ai/arty-engine/src
sudo python3 -m arty_engine runtime install --platform linux-cuda-12.8-x64
python3 -m arty_engine runtime find
```

`install` downloads `arty-runtime-<platform>.zip`, checks its SHA-256 against the digest pinned in
`arty_engine/runtime_release.json`, or the one given with `--sha256` (take it from the release's `SHA256SUMS` after
checking it). A platform with no pin and no `--sha256` is refused; `--allow-unpinned` takes the digest the release's
`SHA256SUMS` lists instead, which only guards against a broken download. It unpacks the zip into
`/srv/ai/arty-engine/runtime/runtime-b12110-<platform>/` and points the `runtime/server` and `runtime/worker` links
there, so a new release is one changed link; `--replace` moves the old folder aside before the new one goes in and
puts it back if that fails. Platforms: `linux-x64` (CPU only), `linux-cuda-12.8-x64`,
`linux-cuda-13.4-x64`, `linux-vulkan-x64`, `linux-rocm-10.0-x64`, `windows-x64`, `windows-cuda-12.4-x64`,
`windows-cuda-13.4-x64`, `windows-vulkan-x64`. There is none for macOS yet; [macos.md](macos.md#the-model-runtime) has the
steps to build one. The CUDA builds need NVIDIA's CUDA runtime libraries; list their folder
in `library_path`.

To use a runtime zip from somewhere else, set `runtime_url` in `engine.json` (or pass `--url`) together with
`--sha256`, the zip's SHA-256. `runner_binary` may name the binary, its link, or the runtime folder; in a folder the
engine looks for `arty-runtime-server` and then `server`, and a folder unpacked from an earlier official build zip
works as it is.

`tools/package_runtime.py` builds these zips from the official build archives (it checks the archive's SHA-256, renames
the binaries, adds the licence files and writes `SHA256SUMS`); publishing them is a separate, manual step. For Linux
builds it ships only the libraries the two binaries load (and the backend modules the runtime opens by name, such as
`libggml-cpu-*.so`), gives the runtime's own libraries `libarty-runtime*` names and rewrites the links to them with
`patchelf` (`apt install patchelf`, or `--patchelf <path>`). For Windows builds it ships only the DLLs the two `.exe`
files import (and the backend modules), renames the runtime's own DLLs to `arty-runtime*.dll` and rewrites the import
tables with [lief](https://lief.re) (`pip install lief`, needed only to package Windows builds). For macOS
builds, made with `tools/build-runtime-macos.sh`, it ships the two programs as they are, since they load only libraries of
the system. A Windows archive without a LICENSE file gets the MIT text from THIRD_PARTY_NOTICES, and the OpenMP runtime ships with
its own licence file.

### A second runtime beside the default one

Besides the default release, the engine pins `runtime-b12232-ptq`, a runtime build that also reads the PTQ1_0
weight format (Linux, CUDA 12.8 only). Its zip carries its licence files next to the binaries, like the default
release's. Install it with `--release`:

```bash
sudo python3 -m arty_engine runtime install --release runtime-b12232-ptq --platform linux-cuda-12.8-x64
```

It goes into `/srv/ai/arty-engine/runtime/runtime-b12232-ptq-linux-cuda-12.8-x64/`, beside the default runtime. The
`server` and `worker` links are left alone, so every model keeps running on the default runtime until its
`model_settings` name the second one ([Configuration](configuration.md#a-second-runtime-for-some-models)).
The command downloads the zip from the `runtime-b12232-ptq` release of this repository, so it works once that release
is published. `--url` with a local copy of the zip (`file:///path/to/arty-runtime-linux-cuda-12.8-x64.zip`) installs
it before then. Either way the zip is checked against the SHA-256 this engine pins for that release: `--sha256` only
applies to the default release, and `runtime_url` from `--config` is only used for the default release. `--replace`
installs it again over the same folder.

`tools/package_runtime.py --release runtime-b12232-ptq` builds that zip from the build archive and writes it to
`<out>/runtime-b12232-ptq/`, so it never replaces the default release's zip or its `SHA256SUMS` line. A release other
than the default one needs `--notices <file>`: the notices file shipped in its zip as `THIRD_PARTY_NOTICES`, which must
name the release. `--extra-licence <file>` (once per file) ships a licence file the build's code needs beside the
runtime's own `LICENSE`, under the file's own name, which must start with `LICENSE-`, must be unique, and must be
named in the notices file.

### Making a release of the engine

`tools/package_engine.py` makes the release files of the engine's own code from the current commit:

```bash
python3 tools/package_engine.py --out build/release
```

It writes `arty-engine-1.0.0.tar.gz`, every committed file with its licence files under `arty-engine-1.0.0/`, and
`SHA256SUMS`. It refuses while a committed file has changes, while `pyproject.toml`, the README and the version
`GET /api/version` answers differ, or when the tag `v1.0.0` is already on another commit. The same commit gives the same
bytes with the same Python and git, whatever the git settings and attributes of the machine are. It tags and publishes
nothing: putting the tag on the commit it prints and adding both files to that release are separate, manual steps. The
model runtime is not in the archive; it keeps its own releases.

For a new version, change it in `arty_engine/__init__.py`, `pyproject.toml`, the README and this page. A
[small model that guesses ahead](configuration.md#guessing-ahead) for another is off after that until it is measured
again, because its result belongs to one version of the engine.

Whoever downloads both files checks and unpacks them with:

```bash
sha256sum -c SHA256SUMS
tar xzf arty-engine-1.0.0.tar.gz
```

### Extra runtimes

`python3 -m arty_engine extras` lists optional runtimes of other projects, what each one needs and whether this machine
can run it. None is needed, none is on by default, and nothing is downloaded before you agree to its size and licence
([Configuration](configuration.md#extra-runtimes)).

Then write the config the service reads, starting from the shipped one:

```bash
sudo cp /srv/ai/arty-engine/src/deploy/engine.json /srv/ai/arty-engine/engine.json
sudo nano /srv/ai/arty-engine/engine.json
```

Set at least `vram_budget_mb` to a little under your card's memory, and remove the `speculative` and
`internal_models` entries for models you do not have. Then install and start the service:

```bash
sudo cp /srv/ai/arty-engine/src/deploy/arty-engine.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now arty-engine
curl -s --retry 5 --retry-connrefused localhost:11438/api/version
curl -s localhost:11438/api/tags
```

The list of models is empty until you get one ([Use it with any program](any-program.md)). To see what is still missing:

```bash
cd /srv/ai/arty-engine/src
sudo python3 -m arty_engine check --config /srv/ai/arty-engine/engine.json
```

With more than one graphics card, ask the running engine to find the cards and suggest which one each model should use,
then add the settings it prints to `engine.json` and restart the service
([how it chooses](configuration.md#choosing-a-card-for-each-model)):

```bash
cd /srv/ai/arty-engine/src
python3 -m arty_engine gpu-layout --engine http://127.0.0.1:11438
```

To run it in a terminal instead:

```bash
cd /srv/ai/arty-engine/src
python3 -m arty_engine --config /srv/ai/arty-engine/engine.json --verbose
```

`--listen host:port` overrides `listen`. Without `--config`, the engine reads the file named by
`ARTY_ENGINE_CONFIG`, and without either it uses the built-in defaults in [Configuration](configuration.md).

The unit runs the engine as root, and its `MemoryMax=5G` also covers the runtime processes the engine starts,
because they run in the unit's control group. The engine unloads idle models to stay under it
([how](configuration.md#memory-outside-the-card)). When the limit is passed all the same, the kernel kills one process, and
`OOMPolicy=continue` keeps the service running: without that line systemd stops the whole engine. A unit you copied
earlier does not have the line, so copy it again or add it with `sudo systemctl edit arty-engine`:

```ini
[Service]
OOMPolicy=continue
```

Then restart the service.

Before putting the engine on any address other than loopback, read [Security](security.md).

## Uninstalling

Stop the service first, then remove it and the engine's state. `state/slots` holds the saved prompts and slot files,
which can contain what was sent to the models:

```bash
sudo systemctl disable --now arty-engine
sudo rm /etc/systemd/system/arty-engine.service
sudo systemctl daemon-reload
sudo rm -r /srv/ai/arty-engine/state
```

If `state_dir` in `engine.json` names another folder, remove that one. The models stay in `/srv/ai/arty-engine/models`
until you remove them.

## Upgrading an install from before 14 Nov 2026

- `engine.json` names the runtime binary as `runner_binary` now, by default `/srv/ai/arty-engine/runtime/server`
  (make that a link to the runtime binary). A config that still names it under the older key stops the engine with
  "unknown settings"; rewrite it with `tools/write_config.py` (`arty-backend.sh engine-config` on a Proxmox
  install) or rename the key by hand.
- Arty's parts read the engine's address from `ARTY_ENGINE_URL`, and the trainer controller from its
  `arty_engine_url` setting.
- Bench configs need a `listen` of their own (the shipped `engine-test.json` uses 11439).
- Convert the store ([Stores in the older layout](store-migration.md)).
- Rolling back to a version from before `gpu_backend` existed: that version stops with "unknown settings
  gpu_backend" on the newer `engine.json`, so put back the older `engine.json` (or rewrite it with the older
  `tools/write_config.py`) together with the older code, before the engine restarts.
