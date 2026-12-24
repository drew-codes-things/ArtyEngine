# Running the AMD check on a rented container

For a Linux container on a Windows machine (WSL2) that lends out its AMD card and is paid by the second. The check and
its steps are described in [docs/amd-check.md](../docs/amd-check.md). What one such run showed is in
[docs/amd.md](../docs/amd.md). Follow the list in order; `<...>` is yours to fill in.

## 1. Before you pay

- The offer's image: x86-64, ROCm 7.1 or newer with `rocminfo`, Python 3.10 or newer. The check stops before any download
  when `/opt/rocm/.info/version` (or `$ROCM_PATH`) names an older ROCm. `/dev/kfd`, `/dev/dri`, `lspci` and Vulkan are not
  needed.
- The offer's disk: 12 GB free for the run below; AMD's packages were about 0.75 GB to download and 3.1 GB on disk
  ([sizes](#packages-sizes-and-minutes)). Add the size of a `--big-model`.
- The offer's network speed: at 100 Mbit/s the downloads take many paid minutes.
- The provider's machine page needs a browser with WebGL2.
- The three models are named in step 2; write out the commands of steps 2 and 3 before you start.
- Make sure the machine can get the branch. If it isn't on the main branch yet, `--branch <branch>` in step 2 picks it, and
  it must be pushed to the repository you clone from. Without a public branch, pack it on your own machine:

  ```bash
  git bundle create arty-engine.bundle <branch>
  ```

## 2. The first minute

Start the rental and log in as root. If you packed a bundle, send it from your own machine first:

```bash
scp -P <port> arty-engine.bundle root@<machine>:
```

A one-off command, as in `ssh -p <port> root@<machine> <command>`, runs on the rented machine without a shell, so `cd`,
`export`, `&&` and redirects do not work in it. Log in and type the commands below, or send them as a script through
`bash -s`:

```bash
ssh -p <port> root@<machine> bash -s < <script>
```

Install the system packages and clone. With a bundle, write `arty-engine.bundle` in place of the repository address:

```bash
apt-get update && apt-get install -y --no-install-recommends ca-certificates curl git procps python3 python3-venv
git clone --branch <branch> <your copy of the ArtyEngine repository> arty-engine && cd arty-engine
```

Look at the disk and the card. When the second line shows nothing, try `/opt/rocm/bin/rocminfo | grep gfx`; when that shows
nothing either, neither the engine nor the check can use the card, so go to step 6:

```bash
df -h . /tmp
rocminfo | grep gfx
```

Then let the check look, which downloads no runtime, package or model:

```bash
export AMD_CHECK_CHAT_MODEL=hf.co/Qwen/Qwen3-0.6B-GGUF:Q8_0 AMD_CHECK_EMBED_MODEL=hf.co/nomic-ai/nomic-embed-text-v1.5-GGUF:F16 AMD_CHECK_VISION_MODEL=hf.co/Qwen/Qwen3-VL-2B-Instruct-GGUF:Q4_K_M
tools/amd-check.sh --stop-after detect --downloads ../amd-downloads
```

Go on when it says `PASS detect` and `INFO space`. On `NO USABLE AMD CARD HERE` or `FAIL space` go to step 6 and take another
machine. If `rocminfo` works in the provider's own terminal but not over SSH, the shell may lack `LD_LIBRARY_PATH`, `PATH`,
`PYTHONPATH` or `HSA_ENABLE_DXG_DETECTION`: compare `env` with `tr '\0' '\n' < /proc/1/environ` and export what is missing.
Otherwise leave them as the machine sets them.

## 3. The run, detached

In the same shell:

```bash
nohup setsid tools/amd-check.sh --max-minutes 30 --speed --json amd-check-report.json --downloads ../amd-downloads >>amd-check.log 2>&1 </dev/null & sleep 1; tail -f amd-check.log
```

It runs on when the SSH session drops, and Ctrl+C ends only the `tail`. Without a network it says `FAIL network` and stops
within seconds.

## 4. Looking at its progress

- Log in again, `cd arty-engine` and run `tail -f amd-check.log`. It is over when the line `report:` appears.
- `cat amd-check-report.txt` works at any time: both report files are replaced after every step, and the `result:` line says
  when the check is still running.
- To stop it, use `kill -- -<number>` with the number from the line `running as process`.
- When it ended early, export the models again and repeat step 3: `--downloads` keeps the runtime, AMD's packages and the
  models, so the second start goes on with what is there. A second start while the first still runs is refused.

## 5. Copying both reports off

From your own machine, and look at them there before going on:

```bash
scp -P <port> "root@<machine>:arty-engine/amd-check-report.*" .
```

## 6. Ending the rental

**End the rental in the provider's own page and check there that it is gone. The check does not do it, and the machine costs
money until you do.**

## Packages, sizes and minutes

| What | Download | On disk |
|---|---|---|
| System packages: `ca-certificates curl git procps python3 python3-venv` | small | small |
| Model runtime, ROCm build | 0.26 GB | 1.5 GB with the archive kept beside it |
| AMD's ROCm 10.0.0 packages for the card's gfx target | about 0.75 GB (gfx1100); the check counts 1 GB | about 3.1 GB installed; the check counts 5 GB with the temporary files, and 1 GB more for the copy `--downloads` keeps |
| The three models | about 2.83 GB for those in step 2 | the same |
| `--big-model` | the size of that model | the same |

Downloads take about 8 seconds per GB at 1 Gbit/s and 80 seconds at 100 Mbit/s, so the runtime and the three models are
under a minute or about 4 minutes. AMD's packages come on top: about 6 seconds or a minute at those speeds.

The steps themselves took 51 seconds on an RX 7900 XTX, tuning included. Their limits are fixed:

| Option | Longest it adds |
|---|---|
| none: chat, chat on the CPU, embedding, picture | no fixed limit, so set `--max-minutes` |
| `--speed` | eight short answers, two of them on the CPU |
| `--tune` | 10 minutes |
| `--big-model` | its download, one load and one answer |

`--max-minutes 30` is a first guess for the run in step 3; add 10 with `--tune` and the download time with `--big-model`. At
the limit the check stops what it is doing, removes its temporary folder and writes the report, which can take half a
minute more.

The check compares these sizes with the free space of every folder it writes to and stops before the first download when
one has too little. If you know better what AMD's packages take, set `AMD_CHECK_ROCM_PACKAGES_MB` to their download size in MB.

`--stop-after download` goes one step further than `detect` and proves the libraries and the device list without any
model. It needs the runtime and, unless the machine's own ROCm libraries come first anyway, AMD's packages; with
`--downloads` the full run after it uses them again.
