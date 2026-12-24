#!/bin/bash
REFUSED=3
LONGEST_WAIT_SECONDS=60
MOST_EQUAL_REFUSALS=40
MOST_KEPT_BYTES=4096
LEFTOVER_SECONDS=5
equal=0 last=""
while true; do
  exec {opener}<> <(:)
  exec {said}<"/dev/fd/$opener" {keeps}>"/dev/fd/$opener" {opener}>&-
  exec {errors}> >(trap '' INT TERM HUP; tee -p /dev/fd/3 3>&1 >&2 | dd bs=1 count=$MOST_KEPT_BYTES status=none >&$keeps)
  "$@" 2>&$errors {errors}>&- {said}<&- {keeps}>&-
  status=$?
  exec {errors}>&- {keeps}>&-
  [ $status -ne $REFUSED ] && exit $status
  read -r -d '' -t $LEFTOVER_SECONDS -u $said refusal
  exec {said}<&-
  [ "$refusal" = "$last" ] || equal=0
  [ $equal -gt 0 ] || seconds=1
  last=$refusal
  equal=$((equal + 1))
  if [ $equal -eq $MOST_EQUAL_REFUSALS ]; then
    echo "gave up after $equal equal refusals: ${refusal:-no reason given}" >&2
    exit $REFUSED
  fi
  sleep "$seconds"
  seconds=$((seconds * 2 < LONGEST_WAIT_SECONDS ? seconds * 2 : LONGEST_WAIT_SECONDS))
done
