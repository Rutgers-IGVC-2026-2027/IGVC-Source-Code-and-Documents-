#!/usr/bin/env bash

benchmark_paths() {
    if (( $# < 2 )); then
        printf 'Usage: bash %s RUN_DIRECTORY {flat|straight|oblique|barrel}...\n' "${0##*/}" >&2
        exit 64
    fi

    for scene in "${@:2}"; do
        case "$scene" in
            flat|straight|oblique|barrel) ;;
            *) printf 'Unknown benchmark scene: %s\n' "$scene" >&2; exit 64 ;;
        esac
    done

    run_dir="$(realpath -e "$1")"
    repo_root="$(cd "$source_dir/../../.." && pwd -P)"
    case "$run_dir/" in
        "$repo_root/"*) printf 'Use a run directory outside the team checkout.\n' >&2; exit 64 ;;
    esac
    test -d "$run_dir"
    partition="igvc-imu-$(basename "$run_dir")"
}
