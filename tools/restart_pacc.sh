#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
set -euo pipefail

usage() {
    printf 'Usage: %s {b2p01|b2p02|both} <runner-release-directory>\n' "$0"
    printf '%s\n' 'Required release files: runner/pacc_runnerd, runner/send_pacc_runnerd.sh'
}

if [[ ${1:-} == --help ]]; then
    usage
    exit 0
fi
if (( $# != 2 )); then
    usage >&2
    exit 2
fi

case "$1" in
    b2p01|b2p02) hosts=("$1") ;;
    both) hosts=(b2p02 b2p01) ;;
    *) usage >&2; exit 2 ;;
esac

release=$(realpath -e -- "$2")
runner="$release/runner/pacc_runnerd"
sender="$release/runner/send_pacc_runnerd.sh"
for file in "$runner" "$sender"; do
    if [[ ! -s "$file" ]]; then
        printf 'Missing or empty release file: %s\n' "$file" >&2
        exit 2
    fi
done
checksum=$(sha256sum < "$runner")
checksum=${checksum%% *}

ssh_options=(-o BatchMode=yes -o ConnectTimeout=8
             -o ServerAliveInterval=10 -o ServerAliveCountMax=3)

restart_board() {
    local host=$1 staging
    staging=$(ssh -n "${ssh_options[@]}" "$host" \
        'test "$(uname -m)" = riscv64 && mktemp -d "$HOME/pacc-restart.XXXXXXXX"') || return
    if [[ ! "$staging" =~ ^/[A-Za-z0-9/._-]+$ ]]; then
        printf 'Unexpected staging directory on %s: %s\n' "$host" "$staging" >&2
        return 1
    fi
    printf 'Restarting PACC on %s using %s\n' "$host" "$staging"
    scp "${ssh_options[@]}" "$runner" "$sender" "$host:$staging/" || return
    ssh "${ssh_options[@]}" "$host" "bash -s -- '$staging' '$checksum'" <<'BOARD'
set -euo pipefail
cd "$1"
checksum=$2
test -r /lx500/pacc-resvmem.ko
sudo -n true
printf '%s  %s\n' "$checksum" pacc_runnerd | sha256sum -c

exec 9>"$HOME/.vllm-pacc-restart.lock"
if ! flock -n 9; then
    echo 'Another PACC restart is in progress' >&2
    exit 1
fi

devices=(/dev/pacc0 /dev/pacc1 /dev/pacc2 /dev/pacc3)
existing=()
for device in "${devices[@]}"; do
    if [[ -c "$device" ]]; then
        existing+=("$device")
    fi
done
if (( ${#existing[@]} )) && sudo -n fuser -v "${existing[@]}"; then
    echo 'PACC devices are in use' >&2
    exit 1
fi

# The release helper loads the driver, configures the card links and starts the runners.
timeout 300s sudo -n bash ./send_pacc_runnerd.sh </dev/null
for device in "${devices[@]}"; do test -c "$device"; done
sudo -n chmod 666 "${devices[@]}"

# The release helper can continue past an individual card failure.
for lane in 0 1 2 3; do
    subnet=$((lane + 2))
    address=192.168.$subnet.1
    iface=ethpacc$lane
    if [[ -z $(ip -o -4 addr show dev "$iface" to "$address/32") ]]; then
        printf 'Missing address %s on %s\n' "$address" "$iface" >&2
        exit 1
    fi
    printf 'Verifying PACC %s\n' "$lane"
    sudo -n ssh -n -o BatchMode=yes -o ConnectTimeout=6 \
        -o ServerAliveInterval=5 -o ServerAliveCountMax=2 \
        -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR \
        "192.168.$subnet.2" "set -eu
            pid=\$(pgrep -xo pacc_runnerd)
            printf '%s  %s\n' '$checksum' /proc/\"\$pid\"/exe | sha256sum -c
            ps -p \"\$pid\" -o pid=,args="
done
BOARD
}

status=0
for host in "${hosts[@]}"; do
    if restart_board "$host"; then
        printf 'PACC restart verified on %s\n' "$host"
    else
        printf 'PACC restart failed on %s\n' "$host" >&2
        status=1
    fi
done
exit "$status"
