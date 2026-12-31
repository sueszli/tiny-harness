#!/usr/bin/env bash
set -euo pipefail

die() {
    echo "$*" >&2
    exit 1
}

usage() {
    echo "usage: $0 (--model NAME | --gb MIN) [--cpus N] [--duration TIME] [--immediate SECONDS] [--gpus N (H200 only)] COMMAND [ARGS...]" >&2
    die "models: $(cut -d' ' -f1 <<<"$profiles" | paste -sd' ')"
}

excluded_gpu_nodes() {
    local partitions=$1 value=$2 scope
    scope=(-p "$partitions")
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        scope=(--all -n "${SLURM_JOB_NODELIST:?missing allocation nodes}")
    fi
    sinfo "${scope[@]}" -N -h -o '%N %G' |
        awk -v profiles="$profiles" -v min="$value" '
        BEGIN {
            count = split(profiles, rows, "\n")
            for (i = 1; i <= count; i++) {
                split(rows[i], p, " ")
                if (p[2]+0 >= min+0 && p[1] != "rtx6000") allowed[p[3]] = 1
            }
        }
        {
            gsub(/\([^)]*\)/, "", $2)
            count = split($2, resources, ",")
            has_gpu = 0
            for (i = 1; i <= count; i++) {
                split(resources[i], gpu, ":")
                if (gpu[1] != "gpu") continue
                has_gpu = 1
                if (!(gpu[2] in allowed) || gpu[3]+0 < 1) break
            }
            if (has_gpu && i > count) eligible++
            else excluded[$1] = 1
        }
        END {
            if (!eligible) exit 1
            for (node in excluded) print node
        }' | sort | paste -sd,
}

select_gpu_profile() {
    local selector=$1 value=$2 profile type
    partitions=${SLURM_GPU_PARTITION:-gpu}
    case "$selector" in
        --model)
            profile=$(name="$value" awk '$1 == ENVIRON["name"]' <<<"$profiles")
            [[ -n $profile ]] || usage
            read -r model _ type mem <<<"$profile"
            gres=gpu:$type:1
            ;;
        --gb)
            [[ $value =~ ^[1-9][0-9]*$ ]] || usage
            minimum_gb=$value model='' gres=gpu:1 mem=64
            ((value < 80)) || mem=96
            ;;
        *) usage ;;
    esac
}

allocate_gpu() {
    local exclude
    local cpus=1 duration=0-02:00 nodes=1 immediate=180 placement=() step=()

    while (($#)); do
        case "$1" in
            --cpus) cpus=${2:?missing CPU count} ;;
            --duration) duration=${2:?missing duration} ;;
            --immediate) immediate=${2:?missing queue timeout} ;;
            --gpus)
                [[ $model == h200 ]] || die "--gpus requires --model h200"
                nodes=${2:?missing GPU count}
                ;;
            --)
                shift
                break
                ;;
            -*) usage ;;
            *) break ;;
        esac
        shift 2
    done
    [[ $# -gt 0 && $nodes =~ ^[1-9][0-9]*$ && $cpus =~ ^[1-9][0-9]*$ && $immediate =~ ^[1-9][0-9]{0,2}$ && $immediate -le 180 ]] || usage

    if [[ $model == h200 ]]; then
        placement=(-N "$nodes" --ntasks-per-node=1)
        step=(--kill-on-bad-exit=1)
    elif [[ -z $model ]]; then
        exclude=$(excluded_gpu_nodes "$partitions" "$minimum_gb") || die "Cannot select nodes for a GPU with at least $minimum_gb GB"
        [[ -z $exclude ]] || placement=(-x "$exclude")
    fi
    if [[ -n ${SLURM_JOB_ID:-} ]]; then
        step+=(--overlap)
    fi
    local script_dir setup_env project_root
    script_dir=$(dirname "$(readlink -f "$0")")
    setup_env=$script_dir/setup-env.sh
    project_root=$(dirname "$script_dir")
    if [ -n "${TINY_HARNESS_PROJECT_ROOT:-}" ]; then
        [[ $TINY_HARNESS_PROJECT_ROOT == /* && -d $TINY_HARNESS_PROJECT_ROOT ]] || die "Error: TINY_HARNESS_PROJECT_ROOT must be an existing absolute directory: $TINY_HARNESS_PROJECT_ROOT"
        project_root=$(readlink -f "$TINY_HARNESS_PROJECT_ROOT")
    fi
    cd "$project_root"
    unset TINY_HARNESS_GPU_POOL
    SLURM_EXIT_IMMEDIATE=75 SLURM_EXIT_ERROR=75 exec srun --quit-on-interrupt "--immediate=$immediate" -p "$partitions" "${placement[@]}" --gres="$gres" -c "$cpus" --mem="${mem}G" -t "$duration" "${step[@]}" "$setup_env" sh -c '"$@" || exit 2' sh "$@"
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

    local model partitions mem gres minimum_gb
    select_gpu_profile "${1:-}" "${2:-}"
    shift 2
    allocate_gpu "$@"
}

main "$@"
