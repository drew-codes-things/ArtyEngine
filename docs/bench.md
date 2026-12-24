# Benchmarking

`tools/container/` holds the bench helpers that run inside the container: `slice.sh` takes the GPU lock, asks the
controller for the card, unloads the engine's models, runs one bench and puts Arty's main model back; `slice.sh
--show-settings` prints what it would use. A guard process loads the main model back, once and only after the bench has ended: a
TERM, HUP or Ctrl-C to `slice.sh` is passed on to the bench and waited for, and when `slice.sh` itself is killed (`kill -9`) the
guard asks the bench to stop, waits, and does the rest. What the bench leaves running holds it up for a minute at most.
The bench gets no terminal: started from one, its input is empty and `/dev/tty` cannot be opened, because a bench that waits for a
key would keep the main model away. Input from a pipe or a file is passed on.

The lock names the processes that hold it, each with its start time: `slice.sh`, the guard and the bench. When all of them are gone,
after `kill -9` or a restart, the next `slice.sh` takes it over. Otherwise it ends with code 3 and says who holds the lock. A lock
that names no process, from an older `slice.sh` or another program, is never taken over.

The helpers expect to be copied into `/srv/ai/arty-engine`, beside `src`, with
`engine-test.json` from `deploy/` (the bench engine's config) and a `bench-support/` folder holding Arty's
`eval_scoring.py`, `e2e_battery.py` and `eval_images/` from the brain's `tests/` (the folder `bench.py --support`
reads). `bench-args.sh` also points at the brain's `/srv/ai/brain/system-prompt.md` and at the tool lists in this
repository's `tests/fixtures/`. `bench/bench.py` measures a server on load time, first token, generation speed,
Arty's chat battery, coding edits and vision.

Every rate and count in the result file is computed by `bench/throughput.py` from the server's token counts and
durations (nanoseconds). A value the server did not report, or reported as negative or not finite, is the string
`"unavailable"` rather than 0. With `--show-inputs` each rate becomes `{"value", "unit", "samples"}`, where the
samples list the tokens and seconds behind it. `unavailable_speeds` counts the rates a median left out.

`--parts cpu` (not run unless asked for) loads each model in `--cpu-models` without a GPU once per count in
`--thread-counts`, such as `0,4,6`, where `0` leaves the choice to the engine. A count is sent as `num_thread`, so it sets
both the generation and the prompt threads. The result holds the prompt and generation speed for each count, what
`/api/ps` said about the threads, and what the engine read about the machine. Only a machine that does nothing else gives
numbers worth comparing.

`--parts context` (not run unless asked for) looks for the longest useful prompt of each model in `--context-models`: the
engine knows what fits on the card, this measures up to where the model still finds what it was given. For each length in
`--context-lengths` it makes up a text, hides made-up facts in it from 5% to 95% deep, and asks 18 questions: nine about one
long message, and nine in a chat with the `--tools` in which the text came in earlier turns. Five of each nine need one
fact, two need two facts from different places, and two ask for a fact that is not there, where only `UNKNOWN` is right.
An answer that names another number, or calls a tool instead of answering, is wrong. The same `--context-seed` gives the
same texts and questions.

`longest_useful_prompt` in the result names one number and the reason for it. A length is useful when both limits hold:

| Option | Default | Limit |
|---|---|---|
| `--least-recall` | 0.9 | at least this share of the 18 answers is right |
| `--most-first-word-seconds` | 30 | the slower of the two first questions has its first word within this time |

- With 18 questions a recall of 0.9 means at least 17 right: one wrong answer passes (94%), two do not (89%). One answer
  is worth more than five points, so this is a rough test: a model that is right nine times in ten passes a length in
  fewer than half of the runs. Another `--context-seed` shows how much of a result is luck.
- The number is the prompt tokens the server counted for the longest useful length without tools; the tools of the chat
  come on top (`prompt_tokens_by_setting`). Lengths are asked for at 4 characters per token, so the count differs from
  the length asked for.
- A shorter length that failed does not lower the number; the reason names it.
- The first word and the reading speed come from the first question about each text, before the server has it in its cache.
  When the server says it had read more than a tenth of either prompt before, as in a second run with the same seed, the
  first word is `"unavailable"` and the length does not pass, however fast the other one was: take another seed. A model
  whose template puts the tools before the system prompt can hit this at every length after the first, with any seed.
- The run goes from short to long and stops at a length with too many wrong answers to reach three quarters of
  `--least-recall`, with a first word over its limit, with a server error, with a text the server
  cut, or that does not fit in `--num-ctx` with the tools and the answer. A narrow miss does not stop it.
- A server that cuts a prompt without saying so looks like a model that forgets. When it counts fewer tokens than the
  prompt has words, the length ends with "the server cut the text" instead of wrong answers. A small cut, or one by a
  server that counts no tokens, does not show.
- `--context-seconds` (1200) is the most time per model, unloading the others and loading included. A question still
  running then is cut off, and an unfinished length is never named. A server that falls silent in the middle of an answer
  can take longer.
- Every request uses the one `--num-ctx`, so set it to the largest context that fits, and give the part its own
  `--output`: the file holds one `num_ctx` for all its parts.

- `--context-from-engine` asks with the context the engine itself chooses for the model instead of `--num-ctx`.

Results of real runs are in [tested-on.md](tested-on.md).

`--parts prompt` (not run unless asked for) times the first word of a chat with the `--system-prompt`, for each model in
`--prompt-models`: read afresh, from memory, and after a new load that took the saved state back from disk. The model needs
[`prompt_on_disk`](configuration.md#the-fixed-prompt-on-disk). The restore happens in the load, so `restore_seconds` comes on top
of the first word from disk. Reading and restoring take turns (`order`), each after a new load, and each reading starts with other
text, so that nothing of it was read before. `--prompt-tools 40` adds that many made-up tools, marked as fixed
([api.md](api.md#marking-the-fixed-prompt)). `problem` says why there is nothing to compare.

All measurements that need the card can run in one planned session: [bench-session.md](bench-session.md). Its report compares these
numbers, and only when they are valid. Otherwise the step failed, with the reason in the table:

| Number | Valid when |
|---|---|
| Writing speed (`experts`, `sizes`) | The shortest story (`story_tokens`) has at least 250 tokens. The comparison is about a reply of 250, and a story that ends after one token gives any speed |
| Reading speed (`experts`, `sizes`) | At least 1000 tokens were read (`prompt_tokens_read`, without what the server had read before), since the comparison is about a prompt of 1000 |
| First word (`sizes`) | A word or a tool call came, and at most a tenth of the prompt had been read before |
| First word read afresh, from memory and from disk, and the restore (`prompt`) | Every answer had a first word, the saved prompt has at least 1000 tokens, each prompt had at least as many as the saved one, reading was afresh and the state was restored |
| Gain of guessing ahead (`guess`, `pair`) | The shortest answer of each kind (`fewest_tokens`), with and without guessing, has at least 34 tokens. With fewer, one token more or less is over the 3% of loss that is accepted. Asking for 160 as the least would be wrong: a rewritten paragraph is shorter. A type that changed the answers is turned down for that |
| Seconds of a tuning (`experts`) | The runtime wrote all 64 tokens and read at least 600, five for each of the 120 sentences; a try with fewer failed and cannot win |
| Longest useful prompt (`context`) | All 18 questions were answered, the server did not cut the text, and both first words came after a text it had not read before |
| Chat and code (`sizes`) | No request failed |

The card memory is shown and compared with nothing.

`slice-engine.sh` starts the bench engine as `arty-engine-test` through `engine-restart.sh` and benches the address
in that config's `listen` (`127.0.0.1:11439` in `engine-test.json`, so the live engine on 11438 keeps serving). It
stops without benching when that port already answers before the start, when the unit is not running, or when the
unit never answers there; every bench config needs its own port and its own `state_dir`. The result file records
which models the live engine held before and after the bench (`live_engine`); `busy: true` means the two engines
shared the card and the numbers are not clean.

A Qwen3-0.6B draft model for `qwen3:14b` was slower than no speculation at a 24576 context on a 12 GB card, because
it pushes some of the 14B's layers off the GPU; n-gram speculation needs no extra memory and is what Arty runs.
