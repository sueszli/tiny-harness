#!/usr/bin/env bash
set -eu

took_too_long() {
    echo "Error: $* took too long (over 10 minutes)" >&2
    echo "after a lock or cache change, warm up once: srun --immediate=180 ${SLURM_CPU_PARTITION:+-p $SLURM_CPU_PARTITION }-c 8 --mem=20G -t 0-00:30 scripts/setup-env.sh true" >&2
}

run_local() {
    timeout -k 10 600 "$@" <&0 &
    trap "kill -TERM -$! 2>/dev/null" INT TERM
    rc=0
    wait $! || rc=$?
    [ $rc -le 128 ] || wait $! 2>/dev/null || :
    trap - INT TERM
    [ $rc -ne 124 ] || took_too_long "$@"
    exit $rc
}

stop_slurm() {
    trap '' INT TERM
    if [ -n "$1" ]; then
        kill -TERM "$1" 2>/dev/null || :
        for _ in {1..10}; do
            kill -0 "$1" 2>/dev/null || break
            sleep 0.1
        done
        kill -KILL "$1" 2>/dev/null || :
        wait "$1" || :
    fi
    exit "$2"
}

run_slurm() {
    local t0=$SECONDS rc=0 cpus mem=20 delay=180 sizes=(8) launch=() part=()
    [[ -z ${SLURM_CPU_PARTITION:-} ]] || part=(-p "$SLURM_CPU_PARTITION")
    if [[ $1 == scripts/precommit.sh ]]; then
        sizes=(64 32 16 8 4 2 1)
        delay=5
        local limit="60 seconds"
        ready=$(mktemp -d .cpu-XXXXXXXX)
        trap '[[ ! -d $ready ]] || rmdir "$ready"' EXIT
        launch=(sh -c 'rmdir "$1" || exit 2; shift; exec "$@"' sh "$ready")
    fi
    trap 'stop_slurm "${!:-}" 130' INT
    trap 'stop_slurm "${!:-}" 143' TERM
    for cpus in "${sizes[@]}"; do
        if [[ $1 == scripts/precommit.sh ]]; then
            mem=$((cpus > 1 ? cpus * 3 : 4))
        fi
        SLURM_EXIT_IMMEDIATE=75 SLURM_EXIT_ERROR=75 srun --quit-on-interrupt "${part[@]}" -c "$cpus" --mem="${mem}G" -t 0-00:10 --immediate="$delay" "${launch[@]}" "$setup_env" sh -c '"$@" || exit 2' sh "$@" <&0 &
        if [[ $1 == scripts/precommit.sh ]]; then
            while [[ -d $ready ]] && kill -0 "$!" 2>/dev/null; do
                ((SECONDS - t0 < 58)) || stop_slurm "$!" 75
                sleep 0.2
            done
        fi
        wait "$!" && exit 0 || rc=$?
        [[ $rc == 75 && $1 == scripts/precommit.sh && -d $ready ]] || break
    done
    trap - INT TERM
    [ $rc -ne 75 ] || echo "Error: Slurm allocation or setup failed or timed out within ${limit:-3 minutes} (refusing to run on login node)" >&2
    [ $rc -ne 137 ] && [ $rc -ne 143 ] || [ $((SECONDS - t0)) -lt 600 ] || took_too_long "$@"
    exit $rc
}

run_in_job() {
    "$setup_env" true
    run_local "$setup_env" "$@"
}

main() {
    [ $# -gt 0 ] && [ "${1#-}" = "$1" ] || {
        echo "usage: $0 <command>" >&2
        exit 1
    }
    local script_dir setup_env project_root
    script_dir=$(dirname "$(readlink -f "$0")")
    setup_env=$script_dir/setup-env.sh
    project_root=$(dirname "$script_dir")
    if [ -n "${TINY_HARNESS_PROJECT_ROOT:-}" ]; then
        [[ $TINY_HARNESS_PROJECT_ROOT == /* && -d $TINY_HARNESS_PROJECT_ROOT ]] || {
            echo "Error: TINY_HARNESS_PROJECT_ROOT must be an existing absolute directory: $TINY_HARNESS_PROJECT_ROOT" >&2
            exit 1
        }
        project_root=$(readlink -f "$TINY_HARNESS_PROJECT_ROOT")
    fi
    cd "$project_root"
    [ -z "${SLURM_JOB_ID:-}" ] || run_in_job "$@"
    [ "${LOCAL:-}" != 1 ] && command -v srun >/dev/null || run_local "$@"
    run_slurm "$@"
}

main "$@"
