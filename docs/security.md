# Security notes

The engine listens on `127.0.0.1:11438` and asks for no key unless the config lists `api_keys`
([how](configuration.md#api-keys)). Without keys, keep it on loopback or put a reverse proxy with authentication in front
of it. With keys, still use a proxy or tunnel that encrypts, because the engine itself speaks plain HTTP. Requests that carry an `Origin` header from a web page other than
localhost are refused with 403, and so are requests for a `Host` other than localhost while the engine listens on
loopback, which stops other web sites from reaching it through your browser. A proxy that passes its own host name,
or a web app you trust, goes in `allowed_hosts` or `allowed_origins`.

The shipped service unit runs the engine as root (see [Installing](install.md)).

Each model runner the engine starts listens on 127.0.0.1 only and gets its own random key, which the engine reads
from a file only it and the runner can read (removed once the runner is up) and sends with every request, so other
programs on the machine can not use a runner directly. The runners' logs in `state_dir/logs` are written through a
filter that takes out links and the runtime library's names.

## The fixed prompt on disk

For a model with `prompt_on_disk` (off by default), the engine keeps the processed form of the text a program marks with
`fixed_prompt` in `state_dir/slots/<model>`, in files starting with `_fixed-`
([how](configuration.md#the-fixed-prompt-on-disk)). Such a file holds the text's tokens, so treat it like the text itself.
The folder is open to the engine's account only (0700), and so are the files (0600), from before the first byte is written.

With the mark the caller promises that the marked text is the same for everybody and holds nothing private: no names, no
documents, no memory of earlier chats. The engine cannot check that. It refuses a mark on a `user`, `assistant` or `tool`
message, but private text that a program puts into a marked system message is saved, and so is what it puts into tools it
marks as fixed. Put such text after the marked
characters, or in a later system message that is not marked. Every program that can reach the API can set the mark, so
switch `prompt_on_disk` on only when you trust all of them with this.

With `api_keys` set, a state that holds tools is only ever restored from disk for the key that marked them
([how](configuration.md#the-fixed-prompt-on-disk)). A state without tools is common to all keys. While a model stays
loaded, its slots are shared by all callers as before: another key that sends the same tools can then tell from the speed
of the answer that somebody used them. `/api/status` shows every key how many tokens each saved state holds and when it
was used, not what is in it.

Nothing else is written: the runtime reads the marked text alone before the slot is saved, no request reaches the slot
until the file is written or given up, and a file whose token count is not that of the marked text is deleted. The files go
when the setting is switched off, with the model, and [when the engine is uninstalled](install.md#uninstalling).

Slot files saved through `/slots` are separate: they hold whole chats, and only the program that asks for them decides that.
All callers share the slots and the file names, so with `api_keys` set only a key with `manage` saves, restores or erases one.

## Which key counts

With `api_keys` set, a key is taken from `Authorization: Bearer <key>` or from `x-api-key`. When a request has both, the one
in `Authorization` decides alone and `x-api-key` is not looked at, so a wrong key in `Authorization` answers 401 whatever
stands beside it. `x-api-key` counts when `Authorization` is missing or holds something other than a bearer key.

The key in `owner_key_file` is accepted in both headers without an entry in `api_keys`. It may do everything a key with
`manage` may, has no limits and claims `voice`, so keep that file as safe as the engine's config. Listing the same key in
`api_keys` as well changes nothing for it.

## What a key without `manage` can do to others

- Its `keep_alive` never shortens the time another key, the owner or the engine itself holds a model for, on any route: the
  longest hold counts. It may shorten its own hold and make any longer. A key with `manage` sets the time for everybody.
- It can't choose the slot that answers it: an `id_slot` other than `-1` (any slot) answers 403 on every route that passes
  it on, since the slot may hold another caller's chat.
- It can have a model it may use loaded again for everybody, by asking for another `num_ctx` or other load options, and a
  load can unload an idle model to make room. Both wait for the answers in progress. When it does not load that way, a
  model somebody still holds is loaded again as it was, without its cached chats, unless another program took its
  room on a chosen card. Give such a key a `models` list to keep it to the models it needs.
- It reads `/api/ps`, `/api/status`, `/api/workers` and `/metrics` for the whole engine, with the models its `models` list
  leaves out, so hand out keys only to people who may know which models the others run and how busy they are.
- Of what the runtime itself reports it gets only listed fields, so no text of another caller: from `GET /slots` the number,
  the context size and whether the slot is busy; from `GET /props` the number of slots, the context size, the model's alias,
  chat template and first and last token, and whether it takes images or audio; from `GET /lora-adapters` the number and
  scale; from `/metrics` the measurements the engine has a help text for. A key with `manage`, and everybody while no
  `api_keys` are set, gets all of it (`/props` without the build and the model's path). `/health` only says `ok`.

## Who may go first

`"priority": "voice"` goes before every other request and can stop background answers, so it only counts for the
owner's key (`owner_key_file`) and the addresses in `voice_callers`; the key is read from its file each time and
never logged. With `api_keys` set the owner's key counts here from either header, without them only from `Authorization`.
Naming a loopback address lets every program on the machine claim it, and every proxy or tunnel on it that adds no
`Forwarded`, `X-Forwarded-*`, `X-Real-IP` or `Via` header.

## The guests' door

The [door](configuration.md#the-guests-door) has a key of its own, compared in constant time and never logged. That key
opens nothing on the engine's own address, but an engine without `api_keys` needs no key there at all, so keep that
address out of guests' reach. The door speaks plain HTTP: put it on this machine or a network you trust, or behind
something that adds TLS. Requests with the `Origin` of another web page, and on a loopback address those for another
`Host`, are refused as on the engine's own address.

A connection has 10 seconds for its headers and 30 for its body. The door holds 32 connections at once, and of one
address `max_per_caller` and four more, so a stranger needs several addresses to keep others out.

Everyone with the key is one group: the limit per caller goes by address, so callers behind one address share it. What
guests write goes to the same runtime process as everything else, and guests can tell from the speed of answers
whether the machine is in use.

## Extra runtimes

An [extra runtime](configuration.md#extra-runtimes) is another project's program, and it runs with the engine's rights.
That is why `extra_runtimes` is off by default, why only a request from the engine's own machine can install or pick
one, and why only the pinned version from the project's own releases is taken, checked against the SHA-256 in
`arty_engine/extra_runtimes.json` before anything is unpacked. Unpacking reads the same open file that was checked and refuses paths that leave
the folder, names with a NUL, encrypted files, links, device files and more than 16 GB. The checksum proves that it is the listed file, not that the file is harmless. The
same limits on loopback callers and proxies apply as for the load test below.

A program you installed yourself is only taken from `extra_runtime_paths` in engine.json, never from a request, and only
when it belongs to the engine's user and nobody else can write to it or its folder or replace a folder above it; the
interpreter it needs is [checked too](configuration.md#extra-runtimes). Write access of the user's private group, which
nobody else is in, does not count as someone else's. It gets a new random key at every
start. Two of the programs take it only as an argument, where other users of the machine can read it. The key goes to the
port only after a made-up key was refused there; a program of someone else that took the port and refuses it too is not
told apart. A program that can be reached at another address or answers without its key is stopped once it is ready; until
then it may have been open. The engine's own tokens and keys are left out of its environment, but it can read whatever files the engine's user can.
On Windows the files with keys are as private as `state_dir` is, because the engine sets no access list there.

Nothing a key without `manage` sends changes which runtime or pair was measured, is kept or is switched on
([how](configuration.md#extra-runtimes)).

## The load test

`POST /api/load-test`, `POST /api/guess-test` ([guessing ahead](configuration.md#guessing-ahead)) and `POST /api/tune`
([tuning](configuration.md#tuning-a-model-for-this-machine)) unload idle models and load one several times, and so does the
action `measure` of `POST /api/extra-runtimes`. Unless `api_keys` is set, they are open without a key to every request that
comes from a loopback address; with it they also need a key with
`manage`. A reverse proxy or tunnel on the same machine
connects from loopback as well, so the engine cannot tell whom it speaks for by the address. Requests with a header that
proxies add (`Forwarded`, any `X-Forwarded-*`, `X-Real-IP` or `Via`) are refused with 403. A proxy that adds none of
these still passes: block the four routes in the proxy, or have them require a login.
