#!/bin/bash
REFUSED=3
LONGEST_WAIT_SECONDS=60
MOST_EQUAL_REFUSALS=10
said=$(mktemp) || exit 1
trap 'rm -f "$said"' EXIT
equal=0 last=""
while true; do
  exec {errors}> >(trap '' INT TERM HUP; exec tee "$said" >&2)
  "$@" 2>&$errors {errors}>&-
  status=$?
  exec {errors}>&-
  [ $status -ne $REFUSED ] && exit $status
  wait $!
  refusal=$(cat "$said")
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
