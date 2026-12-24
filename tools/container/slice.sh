#!/bin/bash
set -u
SITE=${ARTY_ENGINE_SITE:-/srv/ai/arty-engine/site.env}
[ ! -f "$SITE" ] || . "$SITE"
LOCK=${SLICE_LOCK:-/root/gpu-lock}
ENGINE_PORT=${SLICE_ENGINE_PORT:-11438}
RELOAD_PORT=${SLICE_RELOAD_PORT:-$ENGINE_PORT}
CONTROLLER=${SLICE_CONTROLLER:-${ARTY_CONTROLLER_URL:-}}
WORK_DIR=${SLICE_WORK_DIR:-/srv/ai/arty-engine/src}
MAIN_MODEL=${ARTY_MAIN_MODEL:-}
BENCH_UNIT=arty-engine-test
SLICE_ID="slice-$(date +%s)-$$"
LOCK_REFUSED=3
CONTROLLER_REFUSED=4
NOT_CONFIGURED=5
STOPPED_BEFORE_THE_START=143
LEFTOVER_SECONDS=60
GROUP_TRIES=500
if [ -z "$CONTROLLER" ]; then
  echo "no trainer controller set: put ARTY_CONTROLLER_URL in $SITE (none when there is no controller), or set SLICE_CONTROLLER" >&2
  exit $NOT_CONFIGURED
fi
if [ "${1:-}" = --show-settings ]; then
  printf 'site: %s\ncontroller: %s\nlock: %s\nengine port: %s\nreload port: %s\nwork dir: %s\nmain model: %s\n' \
    "$SITE" "$CONTROLLER" "$LOCK" "$ENGINE_PORT" "$RELOAD_PORT" "$WORK_DIR" "$MAIN_MODEL"
  exit 0
fi
pipes=$(mktemp -d) || exit 1
mkfifo "$pipes/slice" "$pipes/command" || exit 1
exec {opener}<>"$pipes/slice" {slice_news}<"$pipes/slice" {slice_lives}>"$pipes/slice" {opener}>&-
exec {opener}<>"$pipes/command" {command_news}<"$pipes/command" {command_lives}>"$pipes/command" {opener}>&-
rm "$pipes/slice" "$pipes/command"
rmdir "$pipes"
start_of() {
  local found fields
  found=$(cat "/proc/$1/stat" 2>/dev/null) || return 1
  read -ra fields <<< "${found##*) }"
  [[ ${fields[0]} != [ZX] ]] && echo "${fields[19]}"
}
living_owner() {
  local owner
  for owner in $(grep -oE '\b[0-9]+:[0-9]+\b' <<< "$1"); do
    [ "$(start_of "${owner%:*}")" = "${owner#*:}" ] && echo "${owner%:*}" && return 0
  done
  return 1
}
take_lock() {
  local held holder made
  if held=$(cat "$LOCK" 2>/dev/null); then
    if [[ ! $held =~ ^arty-engine\ .*\ [0-9]+:[0-9]+$ ]]; then
      echo "not started: the lock $LOCK is held by \"$held\", which names no process; remove it only when nothing uses the card"
      return 1
    fi
    if holder=$(living_owner "$held"); then
      echo "not started: the lock $LOCK is held by process $holder ($held)"
      return 1
    fi
    echo "the lock $LOCK was left by a slice that is gone ($held); taking it over"
    rm -f "$LOCK"
  fi
  printf 'arty-engine %s %s %s' "$(date +%s)" "$SLICE_ID" "$$:$(start_of $$)" > "$LOCK.$$" && ln -T "$LOCK.$$" "$LOCK"
  made=$?
  rm -f "$LOCK.$$"
  [ $made -eq 0 ] || echo "not started: the lock $LOCK cannot be made"
  return $made
}
holds_lock() {
  grep -qsF " $SLICE_ID " "$LOCK"
}
in_turn() {
  ( flock 9 && "$@" ) 9< "$(dirname "$LOCK")"
}
name_owner() {
  local start
  start=$(start_of "$1") || return 0
  ! holds_lock || printf ' %s' "$1:$start" >> "$LOCK"
}
in_turn take_lock >&2 || exit $LOCK_REFUSED
drop_lock() {
  holds_lock && rm -f "$LOCK"
}
tell_controller() {
  [ "$CONTROLLER" = none ] && { echo skipped; return 0; }
  local status
  status=$(curl -s -m 200 -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' -d "{\"id\":\"$SLICE_ID\"}" "$CONTROLLER/$1")
  echo "$status"
  [ "$status" = 200 ]
}
unload() {
  local loaded
  loaded=$(curl -sf localhost:$1/api/ps) || return 0
  for m in $(echo "$loaded" | python3 -c 'import json,sys; print(" ".join(x["name"] for x in json.load(sys.stdin)["models"]))'); do
    curl -s -m 120 localhost:$1/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" > /dev/null
  done
}
release() {
  unload $ENGINE_PORT
  if systemctl is-active --quiet $BENCH_UNIT; then systemctl stop $BENCH_UNIT; fi
  sleep 2
  if [ -n "$MAIN_MODEL" ]; then
    curl -s -m 600 localhost:$RELOAD_PORT/api/generate -d "{\"model\":\"$MAIN_MODEL\"}" > /dev/null
    echo "reloaded on $RELOAD_PORT: $(curl -s localhost:$RELOAD_PORT/api/ps | head -c 300)"
  else
    echo "no ARTY_MAIN_MODEL in $SITE, so no model was reloaded; Arty's next request loads its own main model"
  fi
  echo "trainer controller /done: $(tell_controller done)"
  drop_lock
  echo "released at $(date +%s)"
}
if ! answer=$(tell_controller busy); then
  echo "trainer controller at $CONTROLLER did not hand over the GPU (HTTP $answer); not running. SLICE_CONTROLLER=none skips it"
  drop_lock
  exit $CONTROLLER_REFUSED
fi
command_runs() {
  [ -n "$1" ] && kill -0 -- "-$1" 2>/dev/null
}
wait_for_the_group() {
  local left=$GROUP_TRIES
  while [ $left -gt 0 ] && kill -0 "$1" 2>/dev/null && ! command_runs "$1"; do
    sleep 0.01
    left=$((left - 1))
  done
}
wait_for_the_command() {
  local left=$LEFTOVER_SECONDS
  while [ $left -gt 0 ]; do
    read -r -t 1 -u $command_news
    [ $? -gt 128 ] || return 0
    command_runs "$1" || left=$((left - 1))
  done
}
guard() {
  set +m
  trap '' INT TERM HUP PIPE TTIN TTOU
  exec {slice_lives}>&- {command_lives}>&-
  in_turn name_owner $BASHPID
  holds_lock || exit 1
  local word value started="" ended=""
  while [ -z "$ended" ] && read -r -u $slice_news word value; do
    case $word in
      started) started=$value ;;
      ended) ended=yes ;;
    esac
  done
  [ -z "$started" ] || [ -n "$ended" ] || wait_for_the_group "$started"
  if [ -z "$ended" ] && command_runs "$started"; then
    echo "slice.sh was killed; its command is asked to stop"
    kill -TERM -- "-$started"
  fi
  wait_for_the_command "$started"
  exec {command_news}<&- {slice_news}<&-
  release
  exit 0
}
note_signal() {
  asked=$1
  interrupted=yes
  if command_runs "$command" && kill -s "$1" -- "-$command"; then asked=""; fi
}
wait_through_signals() {
  local found
  status=0
  interrupted=yes
  while [ -n "$interrupted" ]; do
    interrupted=""
    wait "$1"
    found=$?
    [ $found -eq 127 ] || status=$found
  done
}
asked="" command="" interrupted=""
for signal in INT TERM HUP; do trap "note_signal $signal" $signal; done
set -m
guard &
guard=$!
set +m
echo "took lock at $(date +%s) (controller /busy: $answer)"
unload $ENGINE_PORT
sleep 3
cd $WORK_DIR
ended_with=$STOPPED_BEFORE_THE_START
if [ -z "$asked" ]; then
  [ ! -t 0 ] || exec < /dev/null
  SLICE_COMMAND_FD=$command_lives env --default-signal=INT,QUIT setsid -- "$@" <&0 {slice_lives}>&- {slice_news}<&- {command_news}<&- &
  command=$!
  echo "started $command" >&$slice_lives
  wait_for_the_group $command
  [ -z "$asked" ] || note_signal "$asked"
  in_turn name_owner $command
  exec {command_lives}>&-
  wait_through_signals $command
  ended_with=$status
  command=""
fi
exec {command_lives}>&-
echo ended >&$slice_lives
wait_through_signals $guard
if [ $status -ne 0 ]; then
  wait_for_the_command ""
  release
fi
exit $ended_with
