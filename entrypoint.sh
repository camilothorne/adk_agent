#!/bin/bash
set -euo pipefail

MOUNT_POINT="/mnt/gcs"
STATE_DIR="$MOUNT_POINT/adk-state"

echo "Waiting for GCS Fuse mount at $MOUNT_POINT..."

is_mounted() {
    grep -Fq " $MOUNT_POINT " /proc/self/mounts
}

# Wait for the Cloud Run volume mount, not merely the underlying directory.
for ((i = 1; i <= 30; i++)); do
    if is_mounted; then
        echo "GCS Fuse mount is ready."
        break
    fi

    if ((i < 30)); then
        echo "Still waiting... ($i)"
        sleep 1
    fi
done

if ! is_mounted; then
    echo "GCS Fuse volume is not mounted at $MOUNT_POINT; refusing to start without persistent storage." >&2
    exit 1
fi

mkdir -p "$STATE_DIR"

link_state_dir() {
    local target_dir="$1"
    if [[ -L "$target_dir" ]]; then
        if [[ "$(readlink "$target_dir")" != "$STATE_DIR" ]]; then
            echo "$target_dir is a symlink to an unexpected location." >&2
            exit 1
        fi
    elif [[ -e "$target_dir" ]]; then
        echo "$target_dir already exists and is not the expected symlink." >&2
        exit 1
    else
        ln -s "$STATE_DIR" "$target_dir"
    fi
    echo "ADK state directory linked: $target_dir -> $STATE_DIR"
}

link_state_dir "/app/query_companion/.adk"
link_state_dir "/app/rag_companion/.adk"

exec "$@"
