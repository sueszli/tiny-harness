#!/usr/bin/env bash
set -euo pipefail

_die() {
    echo "$*" >&2
    exit 1
}

_usage() {
    echo "usage: $0 [--model NAME] [--count N] -- COMMAND [ARGS...]" >&2
    _die "models: $(cut -d' ' -f1 <<<"$profiles" | paste -sd' ')"
}

main() {
    local profiles='a100-mig-5gb 5 nvidia_a100_1g.5gb 16
a100-mig-10gb 10 nvidia_a100_1g.10gb 16
a100-20gb 20 nvidia_a100_3g.20gb 64
a100-40gb 40 nvidia_a100-sxm4-40gb 64
a40 48 nvidia_a40 64
rtx-a6000 48 nvidia_rtx_a6000 64
a100-80gb 80 nvidia_a100-sxm4-80gb 32
h100 80 nvidia_h100_80gb_hbm3 64
rtx6000 96 nvidia_rtx_pro_6000_blackwell_server_edition 64
h200 141 nvidia_h200 96'

    local model=a100-20gb count=2 profile type partitions mem cpus total_mem
    while (($#)); do
        case "$1" in
            --model)
                (($# >= 2)) || _usage
                model=$2
                shift 2
                ;;
            --count)
                (($# >= 2)) || _usage
                count=$2
                shift 2
                ;;
            --)
                shift
                break
                ;;
            *) _usage ;;
        esac
    done

    [[ $# -ge 1 && -n $1 ]] || _usage
    [[ -z ${SLURM_JOB_ID:-} ]] || _die "run $0 outside a Slurm job"
    profile=$(name="$model" awk '$1 == ENVIRON["name"]' <<<"$profiles")
    [[ -n $profile ]] || _usage
    read -r _ _ type mem <<<"$profile"
    [[ $count =~ ^[1-9][0-9]{0,2}$ ]] || _die "--count must be a positive integer"

    partitions=${SLURM_GPU_PARTITION:-gpu}
    cpus=$((count * 2))
    total_mem=$((count * mem))
    cd "$(dirname "$(readlink -f "$0")")/.."
    TINY_HARNESS_GPU_POOL=$count SLURM_EXIT_IMMEDIATE=75 SLURM_EXIT_ERROR=75 exec srun --quit-on-interrupt --immediate=180 -p "$partitions" -N 1 --ntasks=1 --gres="gpu:$type:$count" -c "$cpus" --mem="${total_mem}G" -t 0-02:00 ./scripts/setup-env.sh sh -c '"$@" || exit 2' sh "$@"
}

main "$@"
