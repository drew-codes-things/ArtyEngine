#!/bin/bash
set -uo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
STEPS=$REPO/tools/amd_check_steps.py
RELEASE=runtime-b12110
RELEASE_API=https://api.github.com/repos/drew-codes-things/ArtyEngine/releases/tags/$RELEASE
ASSET_URL_PREFIX=https://github.com/drew-codes-things/ArtyEngine/releases/download/$RELEASE/arty-runtime-
ROCM_ASSET_KIND=linux-rocm-10.0-x64
VULKAN_ASSET_KIND=linux-vulkan-x64
ROCM_WHEEL_INDEX=https://stable.repo.amd.com/rocm/whl-next/
ROCM_WHEEL_VERSION=10.0.0
ROCM_LIBRARY_FILES="libamdhip64.so.7 libhipblas.so.3 librocblas.so.5"
ROCM_BUILD_TARGETS="gfx908 gfx90a gfx942 gfx950 gfx1010 gfx1011 gfx1012 gfx1030 gfx1031 gfx1032 gfx1033 gfx1034 gfx1035 gfx1036 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1200 gfx1201"
CHAT_MODEL=${AMD_CHECK_CHAT_MODEL:-}
EMBED_MODEL=${AMD_CHECK_EMBED_MODEL:-}
VISION_MODEL=${AMD_CHECK_VISION_MODEL:-}
DRM=${AMD_CHECK_DRM:-/sys/class/drm}
DEV=${AMD_CHECK_DEV:-/dev}
KFD=${AMD_CHECK_KFD:-/sys/class/kfd/kfd/topology/nodes}
WORK_PARENT=${TMPDIR:-/var/tmp}
ENGINE_START_SECONDS=60
ENGINE_LOG_VERBOSITY=4
RUNTIME_LOG_LEVEL=LL""AMA_ARG_LOG_VERBOSITY
STOP_SECONDS=30
TOOL_SECONDS=12
VERSION_SECONDS=8
DEVICE_LIST_SECONDS=60
KILL_SECONDS=5
MINUTE_SECONDS=${AMD_CHECK_MINUTE_SECONDS:-60}
LISTING_SECONDS=30
NETWORK_PROBE=https://github.com/
NETWORK_SECONDS=5
NETWORK_TRIES=2
CURL_CANNOT_WRITE=23
ROCM_ARCHIVE_MB=260
ROCM_UNPACKED_MB=1250
VULKAN_ARCHIVE_MB=100
VULKAN_UNPACKED_MB=100
ROCM_PACKAGES_MB=${AMD_CHECK_ROCM_PACKAGES_MB:-1000}
PACKAGES_UNPACKED_TIMES=4
SCRATCH_MB=100
STALLED_SECONDS=60
DOWNLOAD_TRIES=3
RETRY_SECONDS=${AMD_CHECK_RETRY_SECONDS:-5}
TUNE_TRY_SECONDS=120
TUNE_TOTAL_SECONDS=600
TUNE_LEAST_SECONDS=120
TUNE_FINISH_SECONDS=30
OLDEST_WSL_ROCM=7.1
NO_CARD_CHOICE=-
EXIT_FAILED=1
EXIT_NO_AMD=2
EXIT_TIME_UP=3
EXIT_PARTLY=4
PARTLY_STATUS=3
EXIT_USAGE=64
EXIT_INTERRUPTED=130
STEP_ORDER="detect download config start"

DRY_RUN=false
KEEP=false
INSTALL_ROCM_WHEELS=true
ALLOW_UNPINNED=false
BACKEND=""
STOP_AFTER=""
ENGINE_URL=""
REPORT=$PWD/amd-check-report.txt
JSON_REPORT=""
MAX_MINUTES=""
DEADLINE=""
TIME_UP=false
SPEED=false
TUNE=false
BIG_MODEL=""
MEASURED=""
MACHINE="not known"
THROUGH_WSL=false
SHOWN_CARDS=$NO_CARD_CHOICE
DOWNLOADS=""
WORK=""
LOGS=""
ENGINE_PID=""
PROGRESS_PID=""
ASSET=""
BUILD=""
RUNNER=""
LIBRARIES=""
GFX=""
GPU_SUMMARY=""
ROCM_LIBRARIES="not used"
FAILED=false
PARTLY=false
INTERRUPTED=false
REACHED_END=false
ENDING=false
AMD_SMI_VERSION=""
VULKAN_VERSION=""
NOT_CHECKED=""
MODELS_MB=3370
NO_SPACE=false
RESULTS=()

usage() {
  cat >&2 <<EOF
usage: $0 [--dry-run] [--backend rocm|vulkan] [--stop-after detect|download|config|start]
          [--engine-url URL] [--report FILE] [--json FILE] [--keep] [--no-rocm-wheels] [--allow-unpinned]
          [--downloads FOLDER] [--max-minutes N] [--speed] [--tune] [--big-model MODEL]
  --dry-run          print the plan and change nothing
  --backend          use this backend instead of the one the card suggests
  --stop-after       stop after that step (then clean up and write the report)
  --engine-url       check an engine that is already running instead of starting one
  --report           where the report goes (default: ./amd-check-report.txt)
  --json             also write the report as JSON to this file
  --downloads        keep the downloads in this folder and go on with the ones already there
  --max-minutes      stop after this many whole minutes, clean up and write the report
  --speed            also measure tokens per second, reading and writing, on the card and on the CPU
  --tune             also run the engine's own settings tuning once for the chat model, with the speeds before and after
  --big-model        also pull this model, bigger than the card's memory, and check it is split between card and normal memory
  --keep             keep the temporary folder (runtime, models, logs) for a look afterwards
  --no-rocm-wheels   do not install AMD's ROCm $ROCM_WHEEL_VERSION libraries when the system lacks them
  --allow-unpinned   run a runtime this kit pins no digest for, trusting the release listing alone
The models come from AMD_CHECK_CHAT_MODEL, AMD_CHECK_EMBED_MODEL and AMD_CHECK_VISION_MODEL (hf.co/<owner>/<repo>:<quant>).
EOF
  exit $EXIT_USAGE
}

parse_arguments() {
  while [ $# -gt 0 ]; do
    case "$1" in
      --dry-run) DRY_RUN=true ;;
      --keep) KEEP=true ;;
      --no-rocm-wheels) INSTALL_ROCM_WHEELS=false ;;
      --allow-unpinned) ALLOW_UNPINNED=true ;;
      --speed) SPEED=true ;;
      --tune) TUNE=true ;;
      --big-model) [ $# -ge 2 ] || usage; BIG_MODEL=$2; shift ;;
      --json) [ $# -ge 2 ] || usage; JSON_REPORT=$2; shift ;;
      --downloads) [ $# -ge 2 ] && [ -n "$2" ] || usage; DOWNLOADS=$2; shift ;;
      --max-minutes) [ $# -ge 2 ] || usage; MAX_MINUTES=${2:-none}; shift ;;
      --backend) [ $# -ge 2 ] || usage; BACKEND=$2; shift ;;
      --stop-after) [ $# -ge 2 ] || usage; STOP_AFTER=$2; shift ;;
      --engine-url) [ $# -ge 2 ] || usage; ENGINE_URL=${2%/}; shift ;;
      --report) [ $# -ge 2 ] || usage; REPORT=$2; shift ;;
      -h | --help) usage ;;
      *) echo "unknown option: $1" >&2; usage ;;
    esac
    shift
  done
  case "$BACKEND" in "" | rocm | vulkan) ;; *) echo "--backend must be rocm or vulkan" >&2; usage ;; esac
  [ -z "$MAX_MINUTES" ] || [[ "$MAX_MINUTES" =~ ^[1-9][0-9]{0,3}$ ]] || { echo "--max-minutes must be a whole number from 1 to 9999" >&2; usage; }
  case " $STEP_ORDER " in *" $STOP_AFTER "*) ;; *) [ -z "$STOP_AFTER" ] || { echo "--stop-after must be one of: $STEP_ORDER" >&2; usage; } ;; esac
  [ -n "$CHAT_MODEL" ] && [ -n "$EMBED_MODEL" ] && [ -n "$VISION_MODEL" ] || {
    echo "set AMD_CHECK_CHAT_MODEL, AMD_CHECK_EMBED_MODEL and AMD_CHECK_VISION_MODEL to the models to pull, each as" \
      "hf.co/<owner>/<repo>:<quant>: a small chat model, an embedding model with 768 numbers and a vision model" >&2
    usage
  }
}

asset_url() {
  echo "$ASSET_URL_PREFIX$1.zip"
}

print_optional_plan() {
  $SPEED && printf '\n%s' "     then the speed of the chat model, reading and writing, on the card and on the CPU"
  $TUNE && printf '\n%s' "     then the engine's settings tuning for the chat model, at most $((TUNE_TOTAL_SECONDS / 60)) minutes"
  [ -n "$BIG_MODEL" ] && printf '\n%s' "     then $BIG_MODEL, which must be bigger than the card's memory and split"
  [ -n "$MAX_MINUTES" ] && printf '\n%s' "     and stop wherever it is after $MAX_MINUTES minutes"
  return 0
}

runtime_kind() {
  if [ "$BACKEND" = vulkan ]; then echo $VULKAN_ASSET_KIND; else echo $ROCM_ASSET_KIND; fi
}

estimate_downloads() {
  local url runtime=() packages="" answer sizes="not known" models=("$CHAT_MODEL" "$EMBED_MODEL" "$VISION_MODEL")
  if [ -z "$ENGINE_URL" ]; then
    url=$(asset_url "$(runtime_kind)")
    runtime=(--asset "${url##*/}")
    if [ "$BACKEND" = rocm ] && $INSTALL_ROCM_WHEELS; then
      packages="; AMD's ROCm packages come on top when the machine lacks them: about 0.75 GB to download and 3.1 GB on disk, as measured for gfx1100"
    fi
  fi
  [ -z "$BIG_MODEL" ] || models+=("$BIG_MODEL")
  if answer=$(limited python3 "$STEPS" estimate --release-url "$RELEASE_API" "${runtime[@]}" "${models[@]}" 2>/dev/null); then
    MODELS_MB=${answer%%$'\n'*}
    sizes=${answer#*$'\n'}
  fi
  record INFO download-size "$sizes$packages${DOWNLOADS:+; files already in $DOWNLOADS are not fetched again}"
}

machine_has_library() {
  local folder folders
  if ! $THROUGH_WSL; then
    PATH=$PATH:/usr/sbin:/sbin ldconfig -p 2>/dev/null | grep -F "$1 " >/dev/null
    return
  fi
  IFS=: read -ra folders <<<"${LD_LIBRARY_PATH:-}"
  for folder in "${folders[@]}"; do
    [ ! -e "$folder/$1" ] || return 0
  done
  return 1
}

expects_rocm_packages() {
  local name
  [ "$BACKEND" = rocm ] && $INSTALL_ROCM_WHEELS || return 1
  for name in $ROCM_LIBRARY_FILES; do
    machine_has_library "$name" || return 0
  done
  return 1
}

check_space() {
  local folder=${DOWNLOADS:-$WORK_PARENT} work=$SCRATCH_MB archive=$ROCM_ARCHIVE_MB unpacked=$ROCM_UNPACKED_MB
  local downloaded=--need needs=() note="" detail status
  [ -z "$DOWNLOADS" ] || downloaded=--need-beyond-kept
  if [ -z "$ENGINE_URL" ]; then
    [ "$BACKEND" != vulkan ] || { archive=$VULKAN_ARCHIVE_MB unpacked=$VULKAN_UNPACKED_MB; }
    work=$((work + unpacked))
    needs+=("$downloaded" "$archive" "$folder${DOWNLOADS:+/$(runtime_kind).zip}")
    if expects_rocm_packages; then
      note="; AMD's packages are counted at an assumed $ROCM_PACKAGES_MB MB to download (AMD_CHECK_ROCM_PACKAGES_MB)"
      work=$((work + ROCM_PACKAGES_MB * (1 + PACKAGES_UNPACKED_TIMES)))
      [ -z "$DOWNLOADS" ] || needs+=("$downloaded" "$ROCM_PACKAGES_MB" "$DOWNLOADS/pip-cache")
    fi
    case "$STOP_AFTER" in "" | detect) needs+=("$downloaded" "$MODELS_MB" "$folder${DOWNLOADS:+/models}") ;; esac
  fi
  detail=$(python3 "$STEPS" space "${needs[@]}" --need "$work" "$WORK_PARENT" --need "$SCRATCH_MB" "${TMPDIR:-/tmp}")
  status=$?
  if [ $status -ne 0 ]; then
    record FAIL space "$detail$note"
    return 1
  fi
  record INFO space "$detail$note"
}

cannot_connect() {
  case "$1" in 5 | 6 | 7 | 28 | 124 | 137) return 0 ;; esac
  return 1
}

check_network() {
  local attempt said
  for ((attempt = 1; attempt <= NETWORK_TRIES; attempt++)); do
    [ $attempt -eq 1 ] || sleep 1
    stop_when_time_is_up
    said=$(timeout --foreground -k 1 $((NETWORK_SECONDS + 1)) curl -s -o /dev/null --max-time $NETWORK_SECONDS "$NETWORK_PROBE" 2>&1)
    cannot_connect $? || return 0
  done
  stop_when_time_is_up
  record FAIL network "no network: $NETWORK_PROBE did not answer in $NETWORK_TRIES tries of $NETWORK_SECONDS s, so nothing can be downloaded"
  return 1
}

print_plan() {
  cat <<EOF
AMD check plan (dry run: nothing is downloaded, started or written)
  1. detect the GPU, in under a minute and before any download, and stop when there is no usable AMD card:
     lspci, $DEV/kfd, amdgpu render nodes in $DRM, the card's gfx target (rocminfo, else $KFD),
     vulkaninfo when installed; ROCm when $DEV/kfd is there and the ROCm build carries code for that target, else Vulkan;
     with $DEV/dxg and no $DEV/kfd (Linux inside Windows, WSL2): ROCm when rocminfo shows an AMD gfx target
     then print the estimated size of the downloads, and stop when the disk of a folder they go to has too little space
  2. download release $RELEASE of the model runtime into a temporary folder under $WORK_PARENT and check its sha256
     against the release listing (no listing, no run):
$(asset_url $ROCM_ASSET_KIND)
$(asset_url $VULKAN_ASSET_KIND)
     ROCm only: when the system has no ROCm $ROCM_WHEEL_VERSION libraries, install AMD's
     rocm[libraries,device-<gfx target>]==$ROCM_WHEEL_VERSION packages from $ROCM_WHEEL_INDEX into that folder, as your
     own user (through WSL always, unless --no-rocm-wheels); then ask the runtime which devices it sees
  3. write a temporary engine config listening on a free 127.0.0.1 port
  4. start the engine from $REPO
  5. pull through the engine, from Hugging Face: $CHAT_MODEL, $EMBED_MODEL, $VISION_MODEL
  6. chat check (expects Paris), the same chat on the CPU (num_gpu 0), embed check (768 numbers),
     picture check on a generated picture of the text ROCK 42; after each, the runtime's log must show layers on the
     card (none for the CPU chat)$(print_optional_plan)
  7. record the free card memory the engine reads
  8. write $REPORT
  9. stop the engine and remove the temporary folder
EOF
}

say() {
  (echo "$*") 2>/dev/null
  return 0
}

record() {
  local status=$1 step=$2 detail=$3
  RESULTS+=("$status $step: $detail")
  say "$status $step: $detail"
  [ "$status" != FAIL ] || FAILED=true
  [ "$status" != PARTLY ] || PARTLY=true
  write_report
}

ran_out_of_time() {
  [ -n "$DEADLINE" ] && [ "$SECONDS" -ge "$DEADLINE" ]
}

limited() {
  local left
  if [ -z "$DEADLINE" ]; then
    "$@"
    return
  fi
  left=$((DEADLINE - SECONDS))
  timeout --foreground -k $KILL_SECONDS "$((left > 0 ? left : 1))" "$@"
}

limited_to() {
  local most=$1 left
  shift
  if [ -n "$DEADLINE" ]; then
    left=$((DEADLINE - SECONDS))
    [ "$left" -ge "$most" ] || most=$((left > 0 ? left : 1))
  fi
  timeout -k $KILL_SECONDS "$most" "$@"
}

was_cut_off() {
  { [ "$1" -eq 124 ] || [ "$1" -eq 137 ]; } && ran_out_of_time
}

record_failure() {
  local status=$1 step=$2 detail=$3
  if was_cut_off "$status"; then
    TIME_UP=true
    record INFO "$step" "not finished when the limit of $MAX_MINUTES minutes was reached"
  else
    record FAIL "$step" "$detail"
  fi
}

says_no_space() {
  [[ "$1" == *"No space left"* || "$1" == *"Errno 28"* ]]
}

why_it_stopped() {
  local status=$1 folder=$2
  if $NO_SPACE; then
    echo ": no space left on the disk of $folder"
  elif cannot_connect "$status"; then
    echo ": no network, or a connection that stalled"
  fi
}

try_downloading() {
  local attempt status said
  for ((attempt = 1; ; attempt++)); do
    said=$("$@" 2>&1)
    status=$?
    [ -z "$said" ] || say "$said"
    if [ $status -eq $CURL_CANNOT_WRITE ] || { [ $status -ne 0 ] && says_no_space "$said"; }; then
      NO_SPACE=true
      return $status
    fi
    if [ $status -eq 0 ] || was_cut_off $status || [ $attempt -ge $DOWNLOAD_TRIES ]; then
      return $status
    fi
    say "  try $attempt of $DOWNLOAD_TRIES stopped with code $status, trying again in $RETRY_SECONDS s"
    limited sleep "$RETRY_SECONDS" || return
  done
}

with_progress() {
  local label=$1 status
  shift
  python3 "$STEPS" progress "$label" "${DOWNLOADS:-$WORK}" &
  PROGRESS_PID=$!
  "$@"
  status=$?
  stop_progress
  return $status
}

stop_progress() {
  [ -n "$PROGRESS_PID" ] || return 0
  kill "$PROGRESS_PID" 2>/dev/null
  wait "$PROGRESS_PID" 2>/dev/null
  PROGRESS_PID=""
}

stop_when_time_is_up() {
  ran_out_of_time || return 0
  TIME_UP=true
  finish
}

ask_tool() {
  timeout -k $KILL_SECONDS $TOOL_SECONDS "$@" 2>/dev/null
}

stops_after() {
  [ "$STOP_AFTER" = "$1" ]
}

in_list() {
  case " $2 " in *" $1 "*) return 0 ;; esac
  return 1
}

amd_render_node() {
  local node
  for node in "$DRM"/renderD*; do
    [ -e "$node/device/driver" ] || continue
    if [ "$(basename "$(readlink -f "$node/device/driver")")" = amdgpu ]; then
      basename "$node"
      return 0
    fi
  done
  return 1
}

amd_pci_lines() {
  lspci -nn 2>/dev/null | grep -Ei 'vga|3d|display' | grep -Ei '\[1002:|advanced micro devices|ati ' || true
}

gfx_name() {
  printf 'gfx%d%x%x' "$1" "$2" "$3"
}

override_target() {
  local major minor stepping
  [[ "${HSA_OVERRIDE_GFX_VERSION:-}" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]] || return 1
  major=${BASH_REMATCH[1]} minor=${BASH_REMATCH[2]} stepping=${BASH_REMATCH[3]}
  gfx_name "$major" "$minor" "$stepping"
}

sysfs_target() {
  local version
  version=$(awk '$1 == "gfx_target_version" && $2 > 0 { print $2; exit }' "$KFD"/*/properties 2>/dev/null)
  [[ "$version" =~ ^[0-9]+$ ]] || return 1
  gfx_name $((version / 10000)) $((version / 100 % 100)) $((version % 100))
}

card_target() {
  override_target && return 0
  ask_tool rocminfo | grep -o -m1 'gfx[0-9a-f]*' && return 0
  sysfs_target
}

behind_the_machine_s_libraries() {
  if $THROUGH_WSL && [ -n "${LD_LIBRARY_PATH:-}" ]; then
    echo "$LD_LIBRARY_PATH:$1"
  else
    echo "$1"
  fi
}

is_older_than() {
  [ "$1" != "$2" ] && [ "$(printf '%s\n%s\n' "$1" "$2" | sort -V | head -1)" = "$1" ]
}

image_rocm_version() {
  head -1 "${ROCM_PATH:-/opt/rocm}/.info/version" 2>/dev/null | grep -oE '^[0-9]+(\.[0-9]+)*'
}

detect_wsl_gpu() {
  local found description image_rocm why=""
  THROUGH_WSL=true
  MACHINE="AMD card through WSL ($DEV/dxg, no $DEV/kfd)"
  image_rocm=$(image_rocm_version) || image_rocm=""
  GPU_SUMMARY="$DEV/dxg: yes; $DEV/kfd: no; HSA_ENABLE_DXG_DETECTION: ${HSA_ENABLE_DXG_DETECTION:-not set}; ROCm in the image: ${image_rocm:-version not readable}"
  if ! found=$(python3 "$STEPS" wsl-card); then
    MACHINE="WSL without a visible AMD card ($DEV/dxg, no $DEV/kfd)"
    record FAIL detect "no AMD GPU found: $DEV/dxg is there, as on every WSL machine, but rocminfo shows no AMD gfx target (it must be installed and answer within seconds). $GPU_SUMMARY"
    return $EXIT_NO_AMD
  fi
  read -r GFX SHOWN_CARDS description <<<"$found"
  GPU_SUMMARY="$description; card target: $GFX; $GPU_SUMMARY"
  if [ -n "$image_rocm" ] && is_older_than "$image_rocm" $OLDEST_WSL_ROCM; then
    record FAIL detect "ROCm $image_rocm in the image is older than the $OLDEST_WSL_ROCM an AMD card through WSL needs. $GPU_SUMMARY"
    return $EXIT_NO_AMD
  fi
  if [ -z "$BACKEND" ] && ! in_list "$GFX" "$ROCM_BUILD_TARGETS"; then
    record FAIL detect "the ROCm build carries no code for card target $GFX, and Vulkan is not expected to work through WSL. $GPU_SUMMARY"
    return $EXIT_NO_AMD
  fi
  BACKEND=${BACKEND:-rocm}
  [ "$BACKEND" = rocm ] || why=" (Vulkan is not expected to work through WSL)"
  record PASS detect "backend $BACKEND$why, AMD card through WSL. $GPU_SUMMARY"
}

detect_gpu() {
  if [ -e "$DEV/dxg" ] && [ ! -e "$DEV/kfd" ]; then
    detect_wsl_gpu
    return
  fi
  MACHINE="ordinary Linux"
  detect_native_gpu
}

detect_native_gpu() {
  local pci render kfd=no vulkan_device why=""
  pci=$(amd_pci_lines)
  render=$(amd_render_node) || render=""
  [ -e "$DEV/kfd" ] && kfd=yes
  GFX=$(card_target) || GFX=""
  vulkan_device=$(ask_tool vulkaninfo --summary | grep -m1 'deviceName' | sed 's/.*= *//' || true)
  GPU_SUMMARY="lspci: ${pci:-no AMD display device}; render node: ${render:-none}; /dev/kfd: $kfd; card target: ${GFX:-not readable}${HSA_OVERRIDE_GFX_VERSION:+ (from HSA_OVERRIDE_GFX_VERSION)}; vulkaninfo: ${vulkan_device:-not installed or no device}"
  if [ -z "$render" ]; then
    if [ -n "$pci" ]; then
      record FAIL detect "an AMD card is in lspci but the amdgpu driver gives no render node in $DRM (install the driver, see docs/amd-check.md). $GPU_SUMMARY"
    else
      record FAIL detect "no AMD GPU found. $GPU_SUMMARY"
    fi
    return $EXIT_NO_AMD
  fi
  if [ ! -e "$DEV/dri/$render" ]; then
    record FAIL detect "$render is in $DRM but not in $DEV/dri (a container needs it passed in). $GPU_SUMMARY"
    return $EXIT_NO_AMD
  fi
  if [ -z "$BACKEND" ]; then
    BACKEND=vulkan
    if [ $kfd = no ]; then
      why=" (no /dev/kfd)"
    elif [ -n "$GFX" ] && in_list "$GFX" "$ROCM_BUILD_TARGETS"; then
      BACKEND=rocm
    else
      why=" (the ROCm build carries no code for card target ${GFX:-not readable})"
    fi
  fi
  MACHINE="ordinary Linux with the amdgpu driver"
  record PASS detect "backend $BACKEND$why. $GPU_SUMMARY"
}

published_digest() {
  limited_to $LISTING_SECONDS curl -fsSL --retry 3 -o "$WORK/release.json" "$RELEASE_API" 2>/dev/null || return
  python3 "$STEPS" published-digest "$WORK/release.json" "$ASSET"
}

pinned_digest() {
  if [ -n "${AMD_CHECK_RUNTIME_SHA256:-}" ]; then
    echo "$AMD_CHECK_RUNTIME_SHA256"
  else
    python3 "$STEPS" pinned-digest "$1"
  fi
}

fetch_runtime() {
  with_progress "model runtime" try_downloading limited curl -fL -C - --connect-timeout $TOOL_SECONDS \
    --speed-limit 1 --speed-time $STALLED_SECONDS -sS -o "$2.part" "$1" || return
  mv "$2.part" "$2"
}

download_runtime() {
  local kind archive url published actual pinned second_check status said
  kind=$(runtime_kind)
  url=$(asset_url "$kind")
  ASSET=${url##*/}
  BUILD="release $RELEASE, $kind build"
  archive=${DOWNLOADS:-$WORK}/$kind.zip
  [ -f "$archive" ] || fetch_runtime "$url" "$archive" || {
    status=$?
    record_failure $status download "could not download $url$(why_it_stopped $status "${archive%/*}")"
    return 1
  }
  actual=$(sha256sum "$archive" | cut -d' ' -f1)
  pinned=$(pinned_digest "$kind")
  if [ -n "$pinned" ] && [ "$actual" != "$pinned" ]; then
    rm -f "$archive"
    record FAIL download "$BUILD has sha256 $actual, but this kit pins $pinned, so it will not be run"
    return 1
  fi
  if [ -z "$pinned" ] && [ "$ALLOW_UNPINNED" != true ]; then
    record FAIL download "this kit pins no digest for the $BUILD, so it will not be run; pin one, or pass --allow-unpinned to trust the release listing"
    return 1
  fi
  published=$(published_digest)
  status=$?
  if [ $status -ne 0 ]; then
    if [ -z "$pinned" ]; then
      record_failure $status download "this kit pins no digest for the $BUILD and the release listing could not be read, so it will not be run"
      return 1
    fi
    second_check="the release listing could not be read as a second check"
  elif [ "$actual" != "$published" ]; then
    rm -f "$archive"
    record FAIL download "$BUILD has sha256 $actual, but the release lists $published"
    return 1
  else
    second_check="the release listing agrees"
  fi
  mkdir -p "$WORK/$RELEASE-$kind" && ln -s "$RELEASE-$kind" "$WORK/runtime"
  said=$(python3 "$STEPS" unpack "$archive" "$WORK/runtime" 2>&1) || {
    say "$said"
    ! says_no_space "$said" || NO_SPACE=true
    record FAIL download "could not unpack the $BUILD$(why_it_stopped 1 "$WORK")"
    return 1
  }
  RUNNER=$(find "$WORK/runtime/" -maxdepth 1 -type f -name 'arty-runtime-server' | head -1)
  [ -n "$RUNNER" ] || { record FAIL download "no arty-runtime-server in the $BUILD"; return 1; }
  if [ -n "$pinned" ]; then
    record PASS download "$BUILD, sha256 $actual matches the pinned digest ($second_check)"
  else
    record PASS download "$BUILD, sha256 $actual matches the release listing (this kit pins no digest for it yet)"
  fi
}

linked_libraries() {
  LD_LIBRARY_PATH="$(behind_the_machine_s_libraries "$1")" ldd "$2" 2>&1
}

missing_in() {
  grep 'not found' <<<"$1" | awk '{print $1}' | paste -sd' ' -
}

machine_s_rocm_comes_first() {
  local name folder
  for name in $ROCM_LIBRARY_FILES; do
    folder=$(awk -v name="$name" '$1 == name && $2 == "=>" { sub(/\/[^\/]*$/, "", $3); print $3; exit }' <<<"$1")
    [ -n "$folder" ] && [[ ":${LD_LIBRARY_PATH:-}:" == *":$folder:"* ]] || return 1
  done
}

loaded_rocm_folders() {
  LD_LIBRARY_PATH="$(behind_the_machine_s_libraries "$1")" ldd "$2" 2>/dev/null \
    | awk '$2 == "=>" && $1 ~ /^lib(amdhip64|hipblas|rocblas|hsa-runtime64)\.so/ { sub(/\/[^\/]*$/, "", $3); print $3 }' | sort -u | paste -sd' ' -
}

make_rocm_venv() {
  [ "$BACKEND" = rocm ] && $INSTALL_ROCM_WHEELS || return 0
  python3 -m venv "$WORK/rocm-libs" >/dev/null 2>&1 && return 0
  check_space || return 1
  record FAIL tools "python3 -m venv does not work, and AMD's ROCm packages need it: install the python3-venv package (see docs/amd-check.md), or run with --no-rocm-wheels on a system with ROCm $ROCM_WHEEL_VERSION"
  return 1
}

rocm_library_folders() {
  local name found folder folders=""
  for name in $ROCM_LIBRARY_FILES; do
    found=$(find "$WORK/rocm-libs" -name "$name*" | head -1)
    [ -n "$found" ] || continue
    folder=$(dirname "$found")
    in_list "$folder" "${folders//:/ }" || folders=${folders:+$folders:}$folder
  done
  echo "$folders"
}

installed_device_packages() {
  find "$WORK/rocm-libs" -maxdepth 5 -type d -name 'rocm_sdk_device_*' 2>/dev/null | sed 's/.*rocm_sdk_device_/rocm-sdk-device-/; s/-[0-9].*//' | sort -u | paste -sd' ' -
}

install_rocm_wheels() {
  local package status cache_choice=(--no-cache-dir)
  [ -z "$DOWNLOADS" ] || cache_choice=()
  if [ -z "$GFX" ] || ! in_list "$GFX" "$ROCM_BUILD_TARGETS"; then
    WHEEL_PROBLEM="AMD has no kernel package for card target ${GFX:-not readable} that the ROCm build can use"
    return 1
  fi
  package="rocm[libraries,device-$GFX]==$ROCM_WHEEL_VERSION"
  mkdir -p "$WORK/pip-tmp"
  say "installing AMD's $package into $WORK/rocm-libs (a large download)"
  with_progress "AMD's packages" try_downloading limited env -u PYTHONPATH -u PIP_NO_CACHE_DIR \
    PIP_CACHE_DIR="${DOWNLOADS:-$WORK}/pip-cache" TMPDIR="$WORK/pip-tmp" "$WORK/rocm-libs/bin/pip" install -q "${cache_choice[@]}" --no-compile \
    --disable-pip-version-check --index-url "$ROCM_WHEEL_INDEX" "$package" || {
    status=$?
    WHEEL_PROBLEM="AMD's ROCm packages did not install$(why_it_stopped 1 "$WORK")"
    return $status
  }
  LIBRARIES=$(rocm_library_folders)
  ROCM_LIBRARIES="AMD packages $package, installed: $(installed_device_packages)"
}

check_libraries() {
  local backend_library linked missing loaded status
  WHEEL_PROBLEM=""
  LIBRARIES=""
  [ "$BACKEND" = rocm ] && ROCM_LIBRARIES="system"
  backend_library=$(find "$WORK/runtime/" -maxdepth 1 -name "lib*-${BACKEND/rocm/hip}.so" | head -1)
  [ -n "$backend_library" ] || { record FAIL libraries "no $BACKEND backend library in the $BUILD"; return 1; }
  linked=$(linked_libraries "$WORK/runtime" "$backend_library")
  missing=$(missing_in "$linked")
  if [ -z "$missing" ] && [ "$BACKEND" = rocm ] && $THROUGH_WSL && machine_s_rocm_comes_first "$linked"; then
    ROCM_LIBRARIES="the machine's own, which come first, so AMD's packages would not be used and were not fetched"
  elif [ "$BACKEND" = rocm ] && $INSTALL_ROCM_WHEELS && { [ -n "$missing" ] || $THROUGH_WSL; }; then
    install_rocm_wheels || {
      status=$?
      record_failure $status libraries "${missing:+missing $missing, and }$WHEEL_PROBLEM"
      return 1
    }
    missing=$(missing_in "$(linked_libraries "$LIBRARIES:$WORK/runtime" "$backend_library")")
  fi
  if [ -n "$missing" ]; then
    record FAIL libraries "the $BACKEND build cannot load: $missing (see docs/amd-check.md)"
    return 1
  fi
  $THROUGH_WSL && loaded=$(loaded_rocm_folders "${LIBRARIES:+$LIBRARIES:}$WORK/runtime" "$backend_library")
  record PASS libraries "every library of the $BACKEND backend loads (ROCm libraries: $ROCM_LIBRARIES${LIBRARIES:+, from $LIBRARIES}${loaded:+, loaded from $loaded})"
}

check_devices() {
  local answer status listed prefix=ROCm amd_listed card_choice=()
  [ "$BACKEND" = vulkan ] && prefix=Vulkan
  [ "$SHOWN_CARDS" = "$NO_CARD_CHOICE" ] || card_choice=("ROCR_VISIBLE_DEVICES=$SHOWN_CARDS")
  answer=$(limited_to $DEVICE_LIST_SECONDS env "${card_choice[@]}" LD_LIBRARY_PATH="$(behind_the_machine_s_libraries "${LIBRARIES:+$LIBRARIES:}$WORK/runtime")" \
    "$RUNNER" --list-devices 2>&1)
  status=$?
  listed=$(grep -E "^ *${prefix}[0-9]+:" <<<"$answer")
  if [ -z "$listed" ]; then
    record_failure $status devices "the runtime lists no $prefix device, so models would run on the CPU"
    return 1
  fi
  if [ "$SHOWN_CARDS" != "$NO_CARD_CHOICE" ] && [ "$(wc -l <<<"$listed")" -gt "$(tr ',' '\n' <<<"$SHOWN_CARDS" | wc -l)" ]; then
    record FAIL devices "ROCR_VISIBLE_DEVICES=$SHOWN_CARDS did not hide the integrated graphics: $(paste -sd';' - <<<"$listed")"
    return 1
  fi
  amd_listed=$listed
  [ "$BACKEND" = vulkan ] && amd_listed=$(grep -Ei 'amd|radeon|radv' <<<"$listed")
  if [ -z "$amd_listed" ]; then
    record FAIL devices "the runtime lists only other vendors' Vulkan devices ($(paste -sd';' - <<<"$listed")), so the check would not test the AMD card"
    return 1
  fi
  record PASS devices "$(paste -sd';' - <<<"$amd_listed")"
}

write_config() {
  local port detail folder library_arguments=()
  port=$(python3 "$STEPS" free-port) || { record FAIL config "no free port"; return 1; }
  ENGINE_URL=http://127.0.0.1:$port
  for folder in ${LIBRARIES//:/ }; do
    library_arguments+=(--library "$folder")
  done
  detail=$(python3 "$STEPS" write-config --out "$WORK/engine.json" --work "$WORK" --store "${DOWNLOADS:-$WORK}/models" \
    --port "$port" --backend "$BACKEND" --runner "$RUNNER" "${library_arguments[@]}") || { record FAIL config "$detail"; return 1; }
  record PASS config "$detail"
  $THROUGH_WSL && [ "$BACKEND" = rocm ] || return 0
  detail=$(python3 "$STEPS" recognise "$WORK/engine.json") || { record FAIL recognise "$detail"; return 1; }
  record PASS recognise "$detail"
}

start_engine() {
  local detail chosen status
  (cd "$REPO" && exec env XDG_CACHE_HOME="$WORK/cache" "$RUNTIME_LOG_LEVEL=$ENGINE_LOG_VERBOSITY" python3 -m arty_engine --config "$WORK/engine.json" --verbose) >"$WORK/engine.log" 2>&1 &
  ENGINE_PID=$!
  LOGS=$WORK/state/logs
  detail=$(limited python3 "$STEPS" wait --url "$ENGINE_URL" --seconds $ENGINE_START_SECONDS) || {
    status=$?
    record_failure $status start "$detail; last log lines: $(tail -5 "$WORK/engine.log" | paste -sd'|' -)"
    return 1
  }
  chosen=$(grep -m1 -o 'GPU backend .*' "$WORK/engine.log" | sed 's/model runner [^,]*/model runner from the download/')
  case "$chosen" in
    "GPU backend $BACKEND "*"card memory not readable"*)
      record FAIL start "$detail; $chosen: the engine could read the card's memory with none of amd-smi, rocm-smi or sysfs"
      return 1 ;;
    "GPU backend $BACKEND "*) record PASS start "$detail; $chosen" ;;
    *) record FAIL start "$detail; expected backend $BACKEND, the engine logged: ${chosen:-no backend line}"; return 1 ;;
  esac
}

run_step() {
  local step=$1 detail status
  shift
  stop_when_time_is_up
  detail=$(limited python3 "$STEPS" "$@" --url "$ENGINE_URL")
  status=$?
  if [ $status -eq 0 ]; then
    record PASS "$step" "$detail"
  else
    record_failure $status "$step" "$detail"
    return 1
  fi
}

pull_model() {
  run_step "$1" pull --model "$2" --pause-seconds "$RETRY_SECONDS"
}

check_offload() {
  local step=$1 expect=$2 model=$3 detail status
  if [ -z "$LOGS" ]; then
    NOT_CHECKED="GPU offload (the engine was started outside this check, so its runtime logs are not here)"
    return 0
  fi
  detail=$(python3 "$STEPS" offload --logs "$LOGS" --since "$WORK/log-sizes.json" --expect "$expect" \
    --numbers "$WORK/numbers/$step.json" --engine-log "$WORK/engine.log" --model "$model")
  status=$?
  case $status in
    0) record PASS "offload-$step" "$detail" ;;
    "$PARTLY_STATUS") record PARTLY "offload-$step" "$detail" ;;
    *) record FAIL "offload-$step" "$detail" ;;
  esac
}

run_model_step() {
  local step=$1 expect=$2
  shift 2
  [ -z "$LOGS" ] || python3 "$STEPS" log-sizes --logs "$LOGS" >"$WORK/log-sizes.json"
  run_step "$step" "$@" || return 1
  check_offload "$step" "$expect" "$3"
}

check_models() {
  local vision_ready=true chat_ready=true embed_ready=true
  pull_model pull-chat "$CHAT_MODEL" || chat_ready=false
  pull_model pull-embed "$EMBED_MODEL" || embed_ready=false
  pull_model pull-vision "$VISION_MODEL" || vision_ready=false
  if $chat_ready; then
    run_model_step chat card chat --model "$CHAT_MODEL"
    run_model_step chat-cpu-only cpu chat --model "$CHAT_MODEL" --cpu-only
  fi
  $embed_ready && run_model_step embed card embed --model "$EMBED_MODEL"
  $vision_ready && run_model_step picture card picture --model "$VISION_MODEL" --image-out "$WORK/rock-42.png"
  run_step loaded loaded
  $chat_ready && check_speeds
  [ -z "$BIG_MODEL" ] || check_big_model
  return 0
}

check_speeds() {
  local total=$TUNE_TOTAL_SECONDS left where=()
  [ -z "$LOGS" ] || where=(--logs "$LOGS" --since "$WORK/log-sizes.json")
  if $SPEED; then
    run_model_step speed-card card speed --model "$CHAT_MODEL" --numbers "$WORK/numbers/speed-card.json" "${where[@]}"
    run_model_step speed-cpu cpu speed --model "$CHAT_MODEL" --cpu-only --numbers "$WORK/numbers/speed-cpu.json" "${where[@]}"
  fi
  $TUNE || return 0
  if [ -n "$DEADLINE" ]; then
    left=$((DEADLINE - SECONDS))
    if [ "$left" -lt "$TUNE_LEAST_SECONDS" ]; then
      TIME_UP=true
      record INFO tune "not started: too little is left of the limit of $MAX_MINUTES minutes"
      return 0
    fi
    left=$((left - TUNE_FINISH_SECONDS))
    [ "$left" -ge "$total" ] || total=$left
  fi
  run_model_step tune card tune --model "$CHAT_MODEL" --numbers "$WORK/numbers/tune.json" \
    --try-seconds "$((TUNE_TRY_SECONDS < total ? TUNE_TRY_SECONDS : total))" --total-seconds "$total"
}

check_big_model() {
  pull_model pull-big "$BIG_MODEL" || return 0
  run_model_step big-model split big-model --model "$BIG_MODEL" --backend "$BACKEND" --numbers "$WORK/numbers/big-model.json"
}

record_memory() {
  record INFO memory "$(python3 "$STEPS" card-memory --backend "$BACKEND")"
}

first_line_or() {
  local fallback=$1 line
  shift
  line=$(ask_tool "$@" | head -1)
  echo "${line:-$fallback}"
}

read_tool_versions() {
  local TOOL_SECONDS=$VERSION_SECONDS
  [ -z "$AMD_SMI_VERSION" ] || return 0
  AMD_SMI_VERSION=$(first_line_or 'not installed' amd-smi version)
  VULKAN_VERSION=$(ask_tool vulkaninfo --summary | grep -m1 'Vulkan Instance Version' | sed 's/.*: *//')
}

rocminfo_path() {
  local in_rocm_folder=${ROCM_PATH:-/opt/rocm}/bin/rocminfo
  command -v rocminfo && return
  $THROUGH_WSL && [ -x "$in_rocm_folder" ] && echo "$in_rocm_folder"
}

versions() {
  echo "  kernel: $(uname -r)"
  echo "  os: $(first_line_or unknown sed -n 's/^PRETTY_NAME=//p' /etc/os-release | tr -d '"')"
  if $THROUGH_WSL; then
    echo "  amdgpu driver: none, Windows drives the card"
    echo "  library folders set by the machine: ${LD_LIBRARY_PATH:-none}"
  else
    echo "  amdgpu driver: $(first_line_or 'in the kernel (no module version file)' cat /sys/module/amdgpu/version)"
  fi
  echo "  python: $(python3 --version 2>&1)"
  echo "  engine: $(first_line_or 'not a git checkout' git -C "$REPO" rev-parse --short HEAD)"
  echo "  runtime: ${BUILD:-release $RELEASE (not downloaded)}"
  echo "  ROCm libraries: $ROCM_LIBRARIES"
  echo "  amd-smi: $AMD_SMI_VERSION"
  echo "  rocminfo: $(rocminfo_path || echo 'not installed')"
  echo "  vulkaninfo: $VULKAN_VERSION"
}

overall_result() {
  if $FAILED; then
    echo FAIL
  elif $INTERRUPTED; then
    echo "INCOMPLETE (interrupted; only the steps below ran)"
  elif $TIME_UP; then
    echo "INCOMPLETE (stopped at the limit of $MAX_MINUTES minutes; only the steps below ran)"
  elif ! $ENDING; then
    echo "INCOMPLETE (still running, or ended without a chance to say so; only the steps below ran)"
  elif ! $REACHED_END; then
    echo "INCOMPLETE (the check ended before its last step)"
  elif [ -n "$STOP_AFTER" ]; then
    echo "INCOMPLETE (stopped after $STOP_AFTER as asked; every step that ran passed)"
  elif [ -n "$NOT_CHECKED" ]; then
    echo "INCOMPLETE (not checked: $NOT_CHECKED)"
  elif $PARTLY; then
    echo "PARTLY (a model ran partly on the card and partly on the CPU; see the PARTLY steps)"
  else
    echo PASS
  fi
}

write_report() {
  local line
  read_tool_versions
  {
    echo "ArtyEngine AMD check, $(date -u '+%Y-%m-%d %H:%M UTC')"
    echo "result: $(overall_result)"
    echo "machine: $MACHINE"
    echo "versions:"
    versions
    echo "steps:"
    for line in "${RESULTS[@]}"; do echo "  $line"; done
  } >"$REPORT.part" && mv -f "$REPORT.part" "$REPORT"
  [ -n "$JSON_REPORT" ] || return 0
  [ ! -d "$WORK/numbers" ] || MEASURED=$(python3 "$STEPS" numbers "$WORK/numbers")
  python3 "$STEPS" json-report "$REPORT" "$JSON_REPORT" --measured "$MEASURED" >/dev/null || say "the JSON report could not be written"
}

stop_engine() {
  local waited=0
  [ -n "$ENGINE_PID" ] || return 0
  kill -TERM "$ENGINE_PID" 2>/dev/null
  while kill -0 "$ENGINE_PID" 2>/dev/null && [ "$waited" -lt "$STOP_SECONDS" ]; do
    sleep 1
    waited=$((waited + 1))
  done
  kill -KILL "$ENGINE_PID" 2>/dev/null
  [ -z "$WORK" ] || pkill -f "$WORK/runtime/" 2>/dev/null
  ENGINE_PID=""
}

clean_up() {
  local status=$1 kept=""
  trap - EXIT INT TERM
  ENDING=true
  if $TIME_UP && ! $FAILED; then status=$EXIT_TIME_UP; fi
  stop_progress
  stop_engine
  [ -z "$WORK" ] || pkill -f "$WORK/rocm-libs/" 2>/dev/null
  [ ! -d "$WORK/numbers" ] || MEASURED=$(python3 "$STEPS" numbers "$WORK/numbers")
  [ -z "$DOWNLOADS" ] || kept=", downloads kept in $DOWNLOADS"
  if [ -n "$WORK" ]; then
    if $KEEP; then
      record INFO cleanup "engine stopped, kept $WORK"
    elif rm -rf "$WORK"; then
      record PASS cleanup "engine stopped, temporary folder removed$kept"
    else
      record FAIL cleanup "could not remove $WORK"
    fi
  fi
  write_report
  say "report: $REPORT ($(overall_result))"
  exit "$status"
}

finish() {
  REACHED_END=true
  if $FAILED; then clean_up $EXIT_FAILED; fi
  if $PARTLY; then clean_up $EXIT_PARTLY; fi
  clean_up 0
}

require_tools() {
  local tool missing=""
  for tool in curl python3 sha256sum ldd timeout; do
    command -v "$tool" >/dev/null || missing="$missing $tool"
  done
  [ -z "$missing" ] || { record FAIL tools "missing:$missing (see docs/amd-check.md)"; return 1; }
}

claim_downloads() {
  [ -n "$DOWNLOADS" ] || return 0
  command -v flock >/dev/null || { echo "--downloads needs the flock program (the util-linux package)" >&2; return 1; }
  mkdir -p "$DOWNLOADS" && DOWNLOADS=$(cd "$DOWNLOADS" && pwd) && exec 9>"$DOWNLOADS/lock" || return 1
  flock -n 9 || {
    echo "another check, or a program it left behind, still uses $DOWNLOADS: follow its log, or end it with: pkill -f $DOWNLOADS" >&2
    return 1
  }
  WORK_PARENT=$DOWNLOADS
  rm -rf "$DOWNLOADS"/amd-check-unfinished.*
}

make_work_folder() {
  local name=amd-check
  [ -z "$DOWNLOADS" ] || $KEEP || name=amd-check-unfinished
  WORK=$(mktemp -d "$WORK_PARENT/$name.XXXXXX")
}

main() {
  parse_arguments "$@"
  if $DRY_RUN; then
    print_plan
    exit 0
  fi
  claim_downloads || exit $EXIT_FAILED
  trap '' HUP
  say "running as process $$"
  [ -z "$MAX_MINUTES" ] || DEADLINE=$((SECONDS + MAX_MINUTES * MINUTE_SECONDS))
  trap 'clean_up $?' EXIT
  trap 'INTERRUPTED=true; exit $EXIT_INTERRUPTED' INT TERM
  require_tools || exit $EXIT_FAILED
  say "is there a usable AMD card here? (under a minute, nothing is downloaded for it)"
  detect_gpu || { say "NO USABLE AMD CARD HERE: stopping, nothing was downloaded"; exit $EXIT_NO_AMD; }
  say "yes, there is an AMD card to check"
  if stops_after detect; then
    estimate_downloads
    check_space || exit $EXIT_FAILED
    finish
  fi
  make_work_folder || { check_space && record FAIL work "no temporary folder in $WORK_PARENT"; exit $EXIT_FAILED; }
  if [ -z "$ENGINE_URL" ]; then
    make_rocm_venv && check_network || exit $EXIT_FAILED
  fi
  estimate_downloads
  check_space || exit $EXIT_FAILED
  if [ -z "$ENGINE_URL" ]; then
    download_runtime && check_libraries && check_devices || exit $EXIT_FAILED
    stops_after download && finish
    stop_when_time_is_up
    write_config || exit $EXIT_FAILED
    stops_after config && finish
    start_engine || exit $EXIT_FAILED
    stops_after start && finish
  fi
  check_models
  record_memory
  finish
}

main "$@"
