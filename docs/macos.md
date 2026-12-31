# ArtyEngine on macOS

**Not tried on a Mac yet.** Everything on this page was written and tested on Linux, against made-up answers of the macOS
programs in their usual form. Models on Apple Silicon with Metal are untested. Treat it as a starting point.

| Mac | `gpu_backend` with `auto` | Runtime build |
|---|---|---|
| Apple Silicon (arm64) | `metal`: models run on the chip's graphics | `macos-metal-arm64` |
| Intel (x86_64) | `cpu`: models run on the processor only | `macos-x64` |

`metal` is refused everywhere else, and so are `cuda`, `rocm` and `vulkan` on a Mac. A Python for Intel that runs on Apple
Silicon still gets `metal`.

## The model runtime

There is no published runtime for macOS yet, so `runtime install` says so and downloads nothing. Build one yourself on a Mac.
You need:

- Xcode's command line tools (`xcode-select --install`); the whole of Xcode is not needed;
- `cmake`, which those tools do not hold;
- Python 3.10 or newer. The `python3` of Xcode's command line tools is older;
- the source of build 12110 of the runtime, the one [THIRD_PARTY_NOTICES](../THIRD_PARTY_NOTICES) names, unpacked in a folder.
  The script downloads nothing itself; what the source's own build files do was not checked.

```bash
bash tools/build-runtime-macos.sh --source ~/runtime-source --out ~/runtime-out
```

It builds for the Mac it runs on: arm64 with Metal, x86_64 without. `--processor x86_64` on Apple Silicon makes the Intel
build. Everything of the runtime goes into the two programs, so they load only libraries that every Mac has. The oldest
macOS they are built for is 13.3, and the Intel build needs a processor with AVX2. The script then packs them with
`tools/package_runtime.py`, which refuses a program for another processor, one that loads other libraries, and an unsigned one
for Apple Silicon (the compiler signs them for local use by itself). It prints the zip and its SHA-256. Install the zip with
both; for Intel the platform is `macos-x64`:

```bash
python3 -m arty_engine runtime install --platform macos-metal-arm64 --dir ~/arty-engine/runtime \
  --url "file://$HOME/runtime-out/arty-runtime-macos-metal-arm64.zip" --sha256 <the SHA-256 it printed>
```

To use a runtime you have already, set `runner_binary` to its server. When the builds are published, their names go under
`platforms` and their digests under `sha256` in `arty_engine/runtime_release.json`, and the command works without `--url`.

### Downloads that macOS stops

macOS marks files that a browser downloads and does not start marked programs that Apple has not checked. The engine's
own download and unpacking set no such mark, so a runtime from `runtime install` needs nothing more, also when the zip itself
came from a browser. Nothing is switched off in the system for that. A runtime you unpacked yourself can carry the mark;
`python3 -m arty_engine check` then says so and names the step, unless you have allowed the runtime in the
settings of macOS. Take it only when you trust where the files came from:

```bash
xattr -dr com.apple.quarantine <folder of the runtime>
```

## Setting it up

macOS keeps the folder `/srv` of the defaults out of reach, so put everything in your own folder. From the folder that holds
this repository:

```bash
mkdir -p ~/arty-engine
cp -R . ~/arty-engine/src
cat > ~/arty-engine/engine.json <<END
{
  "store": "$HOME/arty-engine/models",
  "state_dir": "$HOME/arty-engine/state",
  "runner_binary": "$HOME/arty-engine/runtime/server",
  "library_path": [],
  "vram_budget_mb": 10000
}
END
python3 -m arty_engine check --config ~/arty-engine/engine.json
```

Do not start from `deploy/engine.json`: it names `cuda`. Getting a model and asking it something works as in
[Use it with any program](any-program.md).

## Memory on Apple Silicon

The graphics and the processor share one memory, so the engine counts a model in it once:

- **The card's share.** macOS lets its graphics use only a part of the memory and keeps the rest for itself and your programs.
  When you have set that limit (`iogpu.wired_limit_mb`), the engine reads it with `sysctl`. Otherwise macOS does not tell it,
  and the engine takes two thirds: as far as we know that is what macOS allows on smaller Macs, and less than it allows
  on larger ones. A `vram_budget_mb` above the share is lowered to it, so all loaded models together stay within it;
  the log and `/api/status` show the lowered one, and `vram_budget_lowered_from_mb` the one you set. A
  changed limit counts after a restart.
- **What is free.** `vm_stat` tells what is free, what can be dropped, and the file cache; `sysctl hw.memsize` tells the total. Of
  that, 2048 MiB stay untouched: 1024 for the prompts the runtime keeps in memory (`cache_ram_mb`), which fill up only after
  a load, and 1024 so that macOS does not start to swap. The card's free memory is the smaller of its share and what is left.
- **RAM beside the card.** Only what is left after the card's free memory counts as RAM, for example for the experts of a
  mixture of experts model.

An answer that is missing or cannot be right makes the memory unknown (`null` in `/api/status`), never a guess. On an Intel Mac,
and for `num_gpu: 0`, the available memory is used as on Linux.

## Running it as a service

A launchd agent starts the engine when you log in, under your own account and not as root. It ends when you log out. The
commands write the paths of your home folder and your `python3` into the agent; run them in `~/arty-engine/src`, with the
`python3` that is 3.10 or newer first on the `PATH`:

```bash
mkdir -p ~/Library/LaunchAgents ~/Library/Logs
sed -e "s|HOME_FOLDER|$HOME|g" -e "s|PYTHON_PROGRAM|$(command -v python3)|" deploy/arty-engine.plist > ~/Library/LaunchAgents/arty-engine.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/arty-engine.plist
curl -s --retry 5 --retry-connrefused localhost:11438/api/version
```

After a change in `engine.json`, run the `bootout` line below and then the `bootstrap` line again; when `bootstrap` fails, the
old engine is still ending, so repeat it after a moment. launchd starts the engine again when it fails, not when it is stopped. It waits 90 seconds for the models to unload before it kills the engine. When the engine
is killed, a small shell process beside each runtime ends that runtime.

The engine's log is `~/Library/Logs/arty-engine.log`, and nothing shortens it by itself: stop the agent, delete the file and
start the agent again. The logs of the models are in `state/logs`, and `GET /api/logs` shows both.

To stop it and remove the agent:

```bash
launchctl bootout gui/$(id -u)/arty-engine
rm ~/Library/LaunchAgents/arty-engine.plist ~/Library/Logs/arty-engine.log
```

The engine's files stay in `~/arty-engine` until you remove that folder.

## What does not work there

- Load modes are not timed, because the kind of disk is not read.
- `guess-test` keeps no result on Metal, because the graphics driver is not told apart by version.
- Generation is not bound to the performance cores; macOS places threads itself.
- There is no agent for the RPC worker, only for the engine.
- No [extra runtime](configuration.md#extra-runtimes) can be installed.
