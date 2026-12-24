# Checking ArtyEngine on an AMD GPU

ArtyEngine's AMD support has run on one real AMD card so far ([what was and was not tested](amd.md)).
`tools/amd-check.sh` is the check to run on a Linux machine that has an AMD card (a rented cloud machine is fine). It starts from a fresh copy of this repository, puts the
runtime, the models, AMD's packages and pip's and Mesa's caches in a temporary folder under `$TMPDIR` (`/var/tmp` when
that is not set, since `/tmp` is often in memory), and removes it at the end. With `--engine-url` the three models
are pulled into that engine's own store and stay there. It writes `amd-check-report.txt` with a PASS, PARTLY or FAIL line
per step, an overall result and the versions it found, and replaces it after every step.

The report's `machine:` line says which kind of machine it was: ordinary Linux with the amdgpu driver, or an AMD card
reached from Linux inside Windows (WSL2). For a rented container see [tools/amd-rented.md](../tools/amd-rented.md).

## What the machine needs

- An AMD GPU. Inside WSL2 see [the next section](#inside-windows-wsl2). On ordinary Linux the amdgpu driver is loaded: `/dev/dri/renderD*` must exist. For the ROCm build `/dev/kfd` must
  exist too, and the card's gfx target (from `HSA_OVERRIDE_GFX_VERSION`, `rocminfo` or
  `/sys/class/kfd/kfd/topology/nodes/*/properties`) must be one the ROCm build carries code for; otherwise the check
  uses the Vulkan build. AMD's list of cards ROCm supports is the compatibility matrix,
  https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html. Older cards such as the RX 570 only
  work with the Vulkan build.
- Linux on x86-64, Python 3.10 or newer with its `venv` module (the `python3-venv` package on Debian and Ubuntu;
  the ROCm route checks it before downloading), `curl`, `git`, `sha256sum` and `ldd`. `lspci`, `rocminfo`,
  `vulkaninfo` and `amd-smi` are used when they are there.
- For the Vulkan build: the Vulkan loader and Mesa's Vulkan driver (`libvulkan1` and `mesa-vulkan-drivers` on Debian
  and Ubuntu).
- Free disk where the temporary folder goes: about 5 GB for the ROCm build and about 3.5 GB for the Vulkan build.
  That is the runtime (ROCm: 0.26 GB download kept beside 1.25 GB unpacked), the three models (2.83 GB) and the
  512 MB the check's engine keeps free for pulls (`pull_keep_free_mb`). When the machine has no ROCm 10.0 of its own,
  AMD's packages come on top: for gfx1100 they were about 0.75 GB to download and 3.1 GB on disk. The check counts 1 GB
  to download and five times that on the disk, or six times with `--downloads`. Set `AMD_CHECK_ROCM_PACKAGES_MB` to the
  download size in MB when your card's packages differ, and `TMPDIR` to a folder on a disk with room.
- Internet access to GitHub (the runtime), Hugging Face (the models) and, for ROCm without a system install, AMD's
  package index.

## Inside Windows (WSL2)

The card is reached through `/dev/dxg`; there is no `/dev/kfd`, no render node and nothing in `lspci`. Every WSL machine
has `/dev/dxg`, whatever its card, so the check takes the ROCm build only when `rocminfo` shows an AMD gfx target, and
stops otherwise. Vulkan is not expected to work there and is never picked by itself.

- ROCm 7.1 or newer in the image, with `rocminfo`; an older version stops the check before any download.
- AMD's ROCm 10.0.0 packages are installed, since an image's ROCm 7 can have libraries of the same names. They are skipped
  when the folders in `LD_LIBRARY_PATH` hold all of them, because those folders come first and would win anyway. Pass
  `--no-rocm-wheels` to try the image's own.
- The folders the machine put in `LD_LIBRARY_PATH` stay first; the check and the engine add theirs behind them. The
  `libraries` step names the folders the ROCm libraries were really loaded from. If the image lists its own ROCm folder
  there, that one wins.
- Integrated graphics beside a separate card are hidden from the runtime with `ROCR_VISIBLE_DEVICES`, unless you set that
  variable, `HIP_VISIBLE_DEVICES`, `CUDA_VISIBLE_DEVICES` or `GPU_DEVICE_ORDINAL` yourself.
- Memory is read with `amd-smi`; when that does not work, the total comes from `rocminfo` and the memory used by other
  programs is unknown. `rocm-smi` is not asked.

## Driver setup (the only part that needs sudo)

Skip this inside WSL2, where Windows drives the card.

Skip this when `ls -l /dev/kfd /dev/dri/` already lists the devices and your user can open them (many GPU cloud
images come ready). Otherwise:

1. Install the amdgpu driver and ROCm with AMD's guide for your distribution:
   https://rocm.docs.amd.com/projects/install-on-linux/en/latest/
2. Give your user access to the GPU, as AMD's guide says, then log out and in again:
   `sudo usermod -a -G video,render $LOGNAME`
3. For the Vulkan build: `sudo apt install libvulkan1 mesa-vulkan-drivers`
4. For AMD's ROCm packages: `sudo apt install python3-venv` (Debian and Ubuntu)

The check itself never uses sudo.

## Running it

```bash
git clone <your copy of the ArtyEngine repository> arty-engine
cd arty-engine
export AMD_CHECK_CHAT_MODEL=hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0
export AMD_CHECK_EMBED_MODEL=hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:F16
export AMD_CHECK_VISION_MODEL=hf.co/Qwen/Qwen3-VL-2B-Instruct-GGUF:Q4_K_M
tools/amd-check.sh --dry-run
tools/amd-check.sh
cat amd-check-report.txt
```

`--dry-run` prints the plan and changes nothing. The full run takes as long as the downloads do. Send back
`amd-check-report.txt`; with `--keep` the temporary folder (runtime, models, engine and runtime logs) stays for a look,
and the report names it.

The report's `result:` line is `PASS` only when every step ran and passed, the runtime's logs showed layers on the
card for each model, every layer of it, and none for the CPU chat. `PARTLY` means a model ran with some layers on the card
and the rest on the CPU, so its speeds are not the card's own. `FAIL` means a step failed. `INCOMPLETE` means the run was
interrupted, stopped early with `--stop-after`, or could not check the card use (with `--engine-url` the runtime's
logs are not reachable); its reason is on the same line.

Other options: `--backend vulkan` checks the Vulkan build on a machine that also has ROCm, `--stop-after
detect|download|config|start` stops early, `--engine-url http://127.0.0.1:<port>` runs only the model checks
against an engine you started yourself, `--no-rocm-wheels` refuses to install AMD's ROCm packages, and `--report
<file>` writes the report elsewhere. Set `HF_TOKEN` if Hugging Face limits anonymous downloads.

These are off unless you ask for them:

- `--downloads <folder>` keeps the runtime, AMD's packages and the models there instead of removing them, and goes on with
  what an earlier run left.
- `--speed` measures the chat model's tokens per second, reading and writing, on the card and on the CPU.
- `--tune` runs the engine's own [settings tuning](configuration.md#tuning-a-model-for-this-machine) once for the chat
  model, at most 10 minutes, and reports the speeds before and after.
- `--big-model hf.co/<owner>/<repo>:<quant>` pulls a model bigger than the card's memory and checks it is split between the
  card and normal memory. The machine needs the disk and the normal memory for it.
- `--max-minutes <n>` stops the check after that many minutes, cleans up and still writes the report. The result is then
  `INCOMPLETE`, or `FAIL` when a step had failed before.
- `--json <file>` also writes the report as JSON, with the measured numbers under `measured`.

A lost connection does not stop the check. Each download is tried up to three times and goes on from where it stopped, with
a line every 10 seconds; a package of AMD's starts again from its beginning.

Exit codes: 0 no step failed (the `result:` line says whether the run was complete), 1 a step failed, 2 no usable
AMD GPU was found, 3 stopped by `--max-minutes`, 4 a model ran only
partly on the card, 64 a wrong option, 130 interrupted.

## The steps

| Step | What it does | PASS means |
|---|---|---|
| `tools` | the programs above; for ROCm with AMD's packages, `python3 -m venv` | they are all there |
| `detect` | `lspci`, `/dev/kfd`, the amdgpu render node, the card's gfx target and `vulkaninfo` | an amdgpu render node is there; the backend is `rocm` with `/dev/kfd` and a target the ROCm build carries code for, else `vulkan`. Inside WSL2: `rocminfo` shows an AMD gfx target the ROCm build carries code for |
| `network` | asks `https://github.com/` for an answer, two tries of 5 seconds, before the first download | (only shown when it fails: no network) |
| `download-size` | asks the release listing and Hugging Face for the sizes | (information) |
| `space` | compares the free space of the temporary, download, model and pip cache folders with what goes there, less what `--downloads` already holds; also with `--stop-after detect` | (information); too little stops the check before the first download, with the free and needed space and the folder |
| `download` | downloads `arty-runtime-linux-rocm-10.0-x64.zip` or `arty-runtime-linux-vulkan-x64.zip` from ArtyEngine's release `runtime-b12110` | its sha256 equals the digest pinned in `arty_engine/runtime_release.json`; nothing is unpacked or run otherwise. The release listing is a second check: a listing that disagrees fails the step, one that can't be read is noted and the check goes on. While no digest is pinned yet the step fails, unless `--allow-unpinned` is given: then the release listing is the only check, and a listing that can't be read fails the step |
| `libraries` | `ldd` on the runtime's GPU backend library; for ROCm, installs AMD's `rocm[libraries,device-<gfx target>]==10.0.0` packages (the card's own kernel package, never a default one) into the temporary folder when the system lacks them, and uses both folders they put libraries in | every library it needs loads; the report names the device package installed |
| `devices` | asks the runtime which devices it sees | it lists a `ROCm0` device, or a `Vulkan0` device that is AMD's (an Intel or other Vulkan device alone fails), so models run on the card; integrated graphics that should be hidden and are still listed fail the step |
| `config` | writes an engine config on a free 127.0.0.1 port with `gpu_backend` and `runtimes` set | |
| `recognise` (WSL2 only) | asks the engine what it would pick with `gpu_backend` on `auto` | it picks `rocm` and names the card |
| `start` | starts the engine from this checkout, with the runtime's own log level at 4 for that engine alone: at the runtime's default level it does not log how many layers went on the card | it answers, and its start line names the backend and the card's free memory with its source (`amd-smi`, `rocm-smi` or `sysfs`); memory it can't read fails the step |
| `pull-chat`, `pull-embed`, `pull-vision` | pulls the models named in `AMD_CHECK_CHAT_MODEL`, `AMD_CHECK_EMBED_MODEL` and `AMD_CHECK_VISION_MODEL` (each `hf.co/<owner>/<repo>:<quant>`) through the engine | the pull succeeds |
| `chat`, `chat-cpu-only` | asks for the capital of France, on the card and with `num_gpu: 0` | the answer says Paris |
| `embed` | embeds a sentence | 768 numbers come back |
| `picture` | sends a generated picture of the text ROCK 42 | the answer holds the words ROCK and 42, whatever the punctuation |
| `offload-chat`, `offload-embed`, `offload-picture`, `offload-chat-cpu-only` | reads the "offloaded N/M layers to GPU" lines the runtime logged during that step | every layer on the card for each model, 0 for the CPU chat; some layers give PARTLY, with the engine's reason when it logged one. Without such a line the step fails and says the log did not tell, which is not the same as running on the CPU |
| `speed-card`, `speed-cpu` (`--speed`) | a prompt of about 1,200 tokens with a reply of up to 128, after one to warm up; three times on the card, once on the CPU | speeds came back, and the line says how many layers ran on the card and on the CPU; `offload-speed-card` and `offload-speed-cpu` check where the layers were |
| `tune` (`--tune`) | `/api/tune` for the chat model | the tuning was saved, also when nothing was faster (not started with under two minutes left of `--max-minutes`); `offload-tune` wants every layer on the card in every try |
| `pull-big`, `big-model` (`--big-model`) | pulls the model and asks for the capital of France | it is bigger than the card's memory and the answer says Paris; `offload-big-model` wants some layers on the card and the rest in normal memory |
| `loaded` | the engine's `/api/ps` | (information) what is loaded at that moment: after `chat-cpu-only` the chat model is still the copy loaded for the CPU, so its `size_vram` reads 0 |
| `memory` | the free card memory the engine reads now | (information) |
| `cleanup` | stops the engine and its runtimes, removes the temporary folder | |

The variables `AMD_CHECK_DRM`, `AMD_CHECK_DEV`, `AMD_CHECK_KFD`, `AMD_CHECK_MINUTE_SECONDS`, `AMD_CHECK_PROGRESS_SECONDS`, `AMD_CHECK_RETRY_SECONDS` and `AMD_CHECK_RUNTIME_SHA256` exist for the kit's own
tests, which run it against fake folders and a fake runtime; leave them unset on a real run. `AMD_CHECK_RUNTIME_SHA256`
replaces the pinned digest of the runtime, so with it set the `download` step no longer checks the real archive.

## When a step fails

- `no space left` in `download` or `libraries`: the disk of the named folder filled up during the run, and the download is
  not tried again. Free some space, or use another disk with `TMPDIR` or `--downloads`.
- `libraries` names the missing files. For ROCm, a system install of ROCm 10.0 or AMD's packages (the default) fix
  it; AMD's packages need the card's gfx target, so an unreadable target fails here (set
  `HSA_OVERRIDE_GFX_VERSION`, see below). For Vulkan, the two packages above.
- `devices` lists nothing: check that your user is in the `render` and `video` groups and can open `/dev/kfd` and
  the render node. For a card outside AMD's list, the runtime's build notes suggest `HSA_OVERRIDE_GFX_VERSION` set to
  a supported version of the same family (for example `11.0.0` on RDNA3 or `10.3.0` on RDNA2); export it before
  running the check, since the engine and the runtime inherit it. Or try `--backend vulkan`.
- `start` fails: the report quotes the engine's last log lines.
- A wrong answer in `chat` or `picture` with every layer on the GPU points at the runtime build on that card, not at
  the engine; the same check with `--backend vulkan` tells the two apart.
