#!/usr/bin/env bash
set -eu

run_check() {
    local status=0
    "$@" || status=$?
    ((status < 128)) || exit "$status"
    ((rc || ! status)) || rc=$status
}

lint() {
    local rc=0
    run_check uv lock --check
    run_check uv run --frozen prek run --all-files
    run_check uv run --frozen ruff check --isolated --preview --ignore-noqa --select SLF001,PLC2701 .
    run_check uv run --frozen pyright
    run_check uv run --frozen ruff format --check tiny_harness tests
    run_check uv run --frozen vulture --min-confidence 80 tiny_harness tests
    run_check uv run --frozen pyrefly check --min-severity warn tiny_harness
    return "$rc"
}

run_tests() {
    local n=${SLURM_CPUS_PER_TASK:-}
    [[ -n ${SLURM_JOB_ID:-} && $n =~ ^[1-9][0-9]*$ && $n != 1 ]] || exec uv run --frozen pytest -W ignore
    [[ $n =~ ^([2-9]|[1-5][0-9]|6[0-4])$ ]] || n=8
    exec env OMP_NUM_THREADS=1 uv run --frozen pytest -W ignore -p no:cacheprovider -n "$n" --dist=worksteal
}

main() {
    cd "$(dirname "$(readlink -f "$0")")/.."
    if [[ $# == 1 && $1 == --checks ]]; then
        lint
        run_tests
    fi
    if (($#)); then
        echo "usage: $0" >&2
        exit 1
    fi
    exec timeout --foreground --verbose --kill-after=10s 600s scripts/allocate-cpu.sh scripts/precommit.sh --checks
}

main "$@"
