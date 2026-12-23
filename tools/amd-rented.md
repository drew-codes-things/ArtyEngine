# Running the AMD check on a rented container

For a Linux container on a Windows machine (WSL2) that lends out its AMD card and is paid by the second. The check and
its steps are described in [docs/amd-check.md](../docs/amd-check.md). **No such run has been done yet.**

## Start

As root in the container, with your own repository address, branch and models filled in. `--branch` picks the branch to
check; without it git takes the repository's default branch, which may not hold the work you want to test.

```bash
apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git procps python3 python3-venv && git clone --branch <branch> <your copy of the ArtyEngine repository> arty-engine && cd arty-engine
```

```bash
export AMD_CHECK_CHAT_MODEL=hf.co/<owner>/<repo>:<quant> AMD_CHECK_EMBED_MODEL=hf.co/<owner>/<repo>:<quant> AMD_CHECK_VISION_MODEL=hf.co/<owner>/<repo>:<quant>
nohup setsid tools/amd-check.sh --max-minutes 30 --speed --json amd-check-report.json --downloads ../amd-downloads >>amd-check.log 2>&1 </dev/null & sleep 1; tail -f amd-check.log
```

The first lines say within a minute whether there is a usable AMD card, and then about how much will be downloaded. On a
wrong machine the check stops there with `NO USABLE AMD CARD HERE`, before anything is downloaded.

The check runs on when the SSH session drops, and Ctrl+C ends only the `tail`. Log in again, `cd arty-engine` and run
`tail -f amd-check.log`. To stop the check itself use `kill -- -<number>` with the number from the line
`running as process`. The report files are replaced after every step, so they are always worth copying; their `result:`
line says when the check is still running.

When the check was ended early, run the two lines again: `--downloads` keeps the runtime, AMD's packages and the models
in that folder, so the second start goes on with what is there. AMD's packages are then on the disk twice while the
check runs. A second start while the first still runs is refused.

Copy `amd-check-report.txt` and `amd-check-report.json` off the machine before you give it back. The check does not end
the rental.

## Before you start it

- The image needs ROCm 7.1 or newer with `rocminfo`, on x86-64, with Python 3.10 or newer. The check reads the version
  from `/opt/rocm/.info/version` (or `$ROCM_PATH`) and stops before any download when it is older.
- `rocminfo | grep gfx` (or `/opt/rocm/bin/rocminfo | grep gfx`) must show the card. When it shows nothing, neither the engine nor the check can use the card.
- Leave `LD_LIBRARY_PATH`, `PATH`, `PYTHONPATH` and `HSA_ENABLE_DXG_DETECTION` as the machine sets them. A shell opened
  over SSH may lack them: compare `env` with `tr '\0' '\n' < /proc/1/environ` and export what is missing.
- `/dev/kfd`, `/dev/dri`, `lspci` and Vulkan are not needed.

## Packages, sizes and minutes

| What | Download | On disk |
|---|---|---|
| System packages: `ca-certificates curl git procps python3 python3-venv` | small | small |
| Model runtime, ROCm build | 0.26 GB | 1.5 GB with the archive kept beside it |
| AMD's ROCm 10.0.0 packages for the card's gfx target | several GB, not measured | more than the download, not measured |
| The three models | 2.83 GB with the models the check was sized for | the same |
| `--big-model` | the size of that model | the same |

Downloads take about 8 seconds per GB at 1 Gbit/s and 80 seconds at 100 Mbit/s, so the runtime and the three models are
under a minute or about 4 minutes. AMD's packages come on top and are likely the longest part.

The minutes of the steps themselves are not measured either. What is fixed are their limits:

| Option | Longest it adds |
|---|---|
| none: chat, chat on the CPU, embedding, picture | no fixed limit, so set `--max-minutes` |
| `--speed` | eight short answers, two of them on the CPU |
| `--tune` | 10 minutes |
| `--big-model` | its download, one load and one answer |

`--max-minutes 30` is a first guess for the line above; add 10 with `--tune` and the download time with `--big-model`. At
the limit the check stops what it is doing, removes its temporary folder and writes the report, which can take half a
minute more.

`--stop-after detect` is the cheapest first try: it answers in under a minute whether the check can use the card, and
downloads nothing. `--stop-after download` goes one step further and proves the libraries and the device list without any
model. It needs the runtime and, unless the machine's own ROCm libraries come first anyway, AMD's packages; with
`--downloads` the full run after it uses them again.
