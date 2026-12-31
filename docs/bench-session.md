# The measuring session

`bench/session.py` runs the measurements that need the graphics card one after another, on an engine of its own. You start it
by hand. It changes nothing on the live service, and it decides nothing: it says which gains pass the project's margins and
which setting would follow.

**It was only run against a stand-in runtime and a stand-in card so far.** Stay near the machine the first time.

## How to run it

It needs Linux and a graphics card, and the models have to be installed in the live service's store. The setup
prompt and the chat battery it uses are Arty's ([bench.md](bench.md)); without Arty the plan stops at the first missing
file or folder, and `--system-prompt` and `--support` name your own. Run it as the user the live service runs as.

1. Look at the plan. This starts no engine and writes nothing; it reads the card and asks the runtime for its `--help`:

   ```bash
   cd /srv/ai/arty-engine/src
   python3 bench/session.py --models small:4b,middle:14b,big:35b --folder /srv/ai/arty-engine/runs/session --dry-run
   ```

   When a disk is too full right now, the last lines say that the session would not start a step, and which disk it is.

2. Pick a time when nobody needs the assistant. The session does not start a step while the live service has a model loaded.
   `slice.sh` ([bench.md](bench.md)) unloads the models, tells the trainer controller, and puts the main model back afterwards.
3. Start the same command through it, without `--dry-run` and with the time you need the card back:

   ```bash
   /srv/ai/arty-engine/slice.sh python3 bench/session.py --models small:4b,middle:14b,big:35b \
     --folder /srv/ai/arty-engine/runs/session --until 06:30
   ```

4. Read `table.md` in the folder. A folder inside the live service's store or state is refused, and so is one
   in which a file or folder of the session is a link, or one behind a link to a place that is not there. State folders are removed only when `made-folders.json` says a session made them.
   `results.json` holds every number, and `logs/` what each step said.

With `api_keys` on the live service, put a key in `ARTY_ENGINE_KEY`; it is only used to ask whether the service is in use.

## How long it takes

Hours; plan several nights for three models, since every step runs three times. The dry run gives a time for each step and for
all together. When that is over 8 hours or past `--until`, it says so and gives the time with `--short`, which takes every second
of `--expert-sizes` and `--context-lengths` and keeps the three runs. These are guesses from the
file sizes and assumed speeds, not measurements. `--steps context,sizes` runs only some of the steps, and `--folder` keeps
what is done, so the work can be spread over several nights.

| Step | What it measures | Tool behind it |
|---|---|---|
| `context` | The longest prompt from which the model still finds hidden facts | `bench.py --parts context` |
| `guess` | Every type of guessing ahead that needs no second model, with thinking on and off | `guess-test` |
| `pair` | A small model of the same family guessing for the big one, where both fit on the card | `guess-test` |
| `experts` | Often used experts on the card: off, each of `--expert-sizes`, and a tuning | `bench.py --parts speed`, `tune` |
| `prompt` | The setup prompt read afresh, from memory and from disk; once alone and once with 40 made-up tools marked as fixed | `bench.py --parts prompt` |
| `sizes` | Speed, chat and code with the same questions for every model | `bench.py --parts speed,chat,code` |

Steps that are compared run in turns, there and back and there again (A B, B A, A B), so that a card that warms up favours none:
the sizes of the expert cache of one model, and the models in `sizes`. Before each run the session waits until the card is at
`--start-at` (60 C) or cooler, for up to 30 minutes. The table gives the middle value of the runs, the lowest and the highest, and the
card's temperature at the start and the end of each run. Something is only called faster when it gains over 5% and more than the
spread of the runs. `guess-test` and `tune` take their own turns inside a run, and there the card does not cool in between.

A step that cannot run is listed as left out, with the reason: a model that is not installed, no expert layers, a pair that
does not fit. Without `--pairs big:35b=small:1b` the smallest installed model of the family, at most a quarter of the big
one's size, is taken. Guessing with many types is split into one step per type when it would take over an hour.
`guess` and `pair` also measure a model that reads pictures and one whose guessing is set by hand, which `auto` leaves alone.
Only text answers are timed, and the table says so for a model that reads pictures.
A step that takes longer than `--most-step-seconds` (7200) is ended and counts as failed. So does a step in which a request
failed, also when other parts of it gave numbers, and one whose numbers rest on too few tokens
([which numbers count](bench.md)). A changed model, runtime or option gives a failed step new tries.

- The models run with the live service's runtime, cache type, batch sizes and layer settings, and with every live limit on card
  memory, RAM, disk, slots, queue and load time. Guessing ahead is off except in
  `guess` and `pair`.
- The sizes of the expert cache run with all expert layers in RAM, unless the live settings place the layers by hand. `off`
  runs as the model does now.
- The code part needs root and systemd for its sandbox. Without them the table says why it did not run.

## How to stop it

Press Ctrl-C once and wait, up to a minute. The runs of the steps in progress are lost, the finished steps are kept. The same command
goes on where it stopped; a step runs again when the model file, the runtime, an input file or its options have changed.

The table keeps the starts of the session apart. A size of the expert cache is only compared with an `off` from the same start,
with the same settings, model file and runtime build, so `off` runs again when a size is still to do. The models are listed
together only with the same context, settings, runtime build and input files.

It also stops by itself:

| Reason | When it looks |
|---|---|
| The card is warmer than `--hottest` (80 C), or its temperature cannot be read | Before each step and every 5 seconds or so |
| The live service answers a request, has a model loaded, or cannot be asked | Before each step and every 5 seconds or so |
| The disk of the session's folder or of the live service's `store` has less free than the live `pull_keep_free_mb`, or less than 15360 MiB when that is smaller | Before each step and every 5 seconds or so |
| The system disk (`/`) has less than 4096 MiB free | Before each step and every 5 seconds or so |
| It is the time of `--until` | Before each step and every 5 seconds or so |
| Less than `--least-free-mb` (85% of the card) is free | Before each step |

The message about a disk names the disk, what is free, what stays free and which limit that is. The state, the saved prompts and
the logs of the session all go in its folder. The system disk only takes what the runtimes and the system write on their own, such
as temporary files, the system log and the graphics driver's cache of compiled programs; the code part writes its small files under
`/run`. Its limit is therefore smaller. When the folder or the store lies on the system disk, the larger limit counts there.
Everything the session starts runs with a core dump limit of 0, also the code part's units under `systemd-run`, so a crash writes
no copy of its memory to it.

A live service that is not running counts as not in use. A request that reaches the live service during a step finds the card
taken until the step has ended, so it can be slow or fail.

After each step, and however a step ends, the session ends its processes and asks the card whether the memory is free again. It
also does so for processes whose parent was killed. When the memory stays in use for 30 seconds it says `LOOK AT THE CARD` and
stops. When the session itself is killed (`kill -9`), a small helper process ends the rest, but nobody asks the card then: look
with `nvidia-smi`.

Stopping `slice.sh` instead stops the session in the same way, also with `kill -9`, and the main model comes back once the session
has ended. This needs the `slice.sh` of this version: copy it again when `/srv/ai/arty-engine` holds an older one.

| Exit code | Meaning |
|---|---|
| 0 | Every step is done or left out |
| 1 | A step failed; the table says why, and the same command tries it again, twice at most |
| 2 | Not started: a file, an option or the card cannot be read, or the folder cannot be made |
| 3 | Stopped early, also when a file of the session cannot be written, such as on a full disk |
| 4 | The card's memory was not free after a step |
