# Security notes

The engine listens on `127.0.0.1:11438` and has no authentication of its own. Keep it on loopback, or put a reverse
proxy with authentication in front of it. Requests that carry an `Origin` header from a web page other than
localhost are refused with 403, and so are requests for a `Host` other than localhost while the engine listens on
loopback, which stops other web sites from reaching it through your browser. A proxy that passes its own host name,
or a web app you trust, goes in `allowed_hosts` or `allowed_origins`.

The shipped service unit runs the engine as root (see [Installing](install.md)).

Each model runner the engine starts listens on 127.0.0.1 only and gets its own random key, which the engine reads
from a file only it and the runner can read (removed once the runner is up) and sends with every request, so other
programs on the machine can not use a runner directly. The runners' logs in `state_dir/logs` are written through a
filter that takes out links and the runtime library's names.

## Who may go first

`"priority": "voice"` goes before every other request and can stop background answers, so it only counts for the
owner's key (`owner_key_file`) and the addresses in `voice_callers`; the key is read from its file at each claim and
never logged. Naming a loopback address lets every program on the machine claim it, and every proxy or tunnel on it
that adds no `Forwarded`, `X-Forwarded-*`, `X-Real-IP` or `Via` header.

## The load test

`POST /api/load-test` unloads idle models and loads one several times. It is open without a key to every request that
comes from a loopback address. A reverse proxy or tunnel on the same machine connects from loopback as well, so the
engine cannot tell whom it speaks for by the address. Requests with a header that proxies add (`Forwarded`, any
`X-Forwarded-*`, `X-Real-IP` or `Via`) are refused with 403. A proxy that adds none of these still passes: block
`/api/load-test` in the proxy, or have it require a login.
