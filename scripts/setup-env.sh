#!/usr/bin/env bash
[ "${BASH_SOURCE[0]}" = "$0" ] || {
    echo "run scripts/setup-env.sh <command>, do not source it" >&2
    return 1
}

require_slurm() {
    [ "${LOCAL:-}" = 1 ] || [ -n "${SLURM_JOB_ID:-}" ] || ! command -v srun >/dev/null 2>&1 || {
        echo "A Slurm allocation is required. Use scripts/allocate-cpu.sh or scripts/allocate-gpu.sh (or set LOCAL=1)." >&2
        exit 1
    }
}

trap_failures() {
    set -o errtrace -o pipefail
    trap 'exit 75' ERR
    trap 'exit 143' TERM
    trap 'exit 130' INT
}

private_dir() (
    umask 077
    mkdir -p "$1"
    if [[ ! -O $1 || -L $1 ]]; then
        echo "Error: $1 is not a directory owned by $user_name" >&2
        exit 75
    fi
    chmod 700 "$1"
)

use_gpu_paddle() {
    [[ $(uname -sm) == "Linux x86_64" ]] || return 1
    if [[ -n ${TINY_HARNESS_OCR_GPU:-} ]]; then
        [[ $TINY_HARNESS_OCR_GPU == 1 ]]
        return
    fi
    [[ -n ${SLURM_JOB_GPUS:-} || -n ${SLURM_STEP_GPUS:-} || (-n ${CUDA_VISIBLE_DEVICES:-} && ${CUDA_VISIBLE_DEVICES} != NoDevFiles && ${CUDA_VISIBLE_DEVICES} != -1) ]]
}

export_env() {
    export ROOT=${ROOT:-${XDG_CACHE_HOME:-$HOME/.cache}/tiny-harness}
    export CACHE=${CACHE:-$ROOT/cache} HF_HOME=${HF_HOME:-$ROOT/hf} OMP_NUM_THREADS=${OMP_NUM_THREADS:-${SLURM_CPUS_PER_TASK:-1}}
    export UV_CACHE_DIR=${UV_CACHE_DIR:-$CACHE/uv} UV_PYTHON_INSTALL_DIR=${UV_PYTHON_INSTALL_DIR:-$CACHE/python} TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$CACHE/triton} TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$CACHE/inductor} VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-$CACHE/vllm} PADDLE_PDX_CACHE_HOME=${PADDLE_PDX_CACHE_HOME:-$CACHE/paddlex}
    local venv_suffix=""
    use_gpu_paddle && venv_suffix="-gpu"
    VENV=$node_cache/venv-$(sha256sum "$repo/uv.lock" | cut -c1-16)$venv_suffix
    export UV_PROJECT_ENVIRONMENT=$VENV/venv PYTHONPYCACHEPREFIX=$VENV/pyc UV_LINK_MODE=copy UV_NO_SYNC=1 PYTHONPATH=$repo${PYTHONPATH:+:$PYTHONPATH}
}

job_tmpdir() {
    part=""
    TMPDIR=$(mktemp -d "${TMPDIR:-/tmp}/tiny-harness-$user_name.XXXXXXXX")
    trap 'rm -rf "$TMPDIR" ${part:+"$part"}' EXIT
    export TMPDIR XDG_CACHE_HOME=$TMPDIR/xdg NUMBA_CACHE_DIR=$TMPDIR/numba
}

install_gpu_paddle() {
    "$VENV/venv/bin/python" -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('paddle') else 1)" || return 0
    local wheel="paddlepaddle-gpu @ https://paddle-whl.cdn.bcebos.com/stable/cu126/paddlepaddle-gpu/paddlepaddle_gpu-3.2.1-cp312-cp312-linux_x86_64.whl"
    uv pip uninstall --python "$VENV/venv/bin/python" -q paddlepaddle
    if uv export --locked --only-group ocr-gpu --no-emit-project --project "$repo" >"$TMPDIR/ocr-gpu.txt" 2>/dev/null; then
        uv pip install --python "$VENV/venv/bin/python" -q --no-deps -r "$TMPDIR/ocr-gpu.txt"
    else
        uv pip freeze --python "$VENV/venv/bin/python" >"$TMPDIR/constraints.txt"
        uv pip install --python "$VENV/venv/bin/python" -q -c "$TMPDIR/constraints.txt" "$wheel"
    fi
}

build_archive() {
    echo "Building the venv. If the job times out, run once from the project root: srun --immediate=180 ${SLURM_CPU_PARTITION:+-p $SLURM_CPU_PARTITION }-c 8 --mem=20G -t 0-00:30 scripts/setup-env.sh true" >&2
    uv sync --frozen -q --no-install-project --project "$repo"
    if use_gpu_paddle; then
        install_gpu_paddle
    fi
    "$VENV/venv/bin/python" -m compileall -q -j 0 "$VENV/venv/lib" >/dev/null 2>&1 || true
    part=$(mktemp "$1.XXXXXXXX")
    tar -C "$VENV" -cf - venv pyc | zstd -q -1 -T0 >"$part"
    mv "$part" "$1"
    part=""
}

fill_venv() {
    rm -rf "$VENV"
    mkdir -p "$VENV" "${1%/*}"
    if [ -f "$1" ]; then
        zstd -q -d -c "$1" | tar -C "$VENV" -xf -
    else
        build_archive "$1"
    fi
    touch "$VENV/ready"
}

sync_venv() {
    exec 9>"$VENV.lock"
    flock 9
    [ -f "$VENV/ready" ] || fill_venv "$CACHE/venv/${VENV##*/}.tar.zst"
    exec 9>&-
}

archive_tool() {
    if command -v zstd >/dev/null 2>&1; then
        archive_cmd=zstd
        archive_ext=tar.zst
    else
        archive_cmd=gzip
        archive_ext=tar.gz
    fi
}

unpack_archive() {
    if [ "$3" = zstd ]; then
        zstd -q -d -c "$1" | tar -C "$2" -xf -
    else
        gzip -d -c "$1" | tar -C "$2" -xf -
    fi
}

build_lean_archive() {
    if [ "${4:-full}" != lean-only ]; then
        echo "Packing the Lean toolchain. If the job times out, run once from the project root: srun --immediate=180 ${SLURM_CPU_PARTITION:+-p $SLURM_CPU_PARTITION }-c 8 --mem=20G -t 0-00:30 scripts/setup-env.sh true" >&2
    fi
    part=$(mktemp "$1.XXXXXXXX")
    if [ "$3" = zstd ]; then
        (cd "$2" && find bin lib -xtype f \( -path bin/lean -o -name '*.so*' -o -name '*.olean*' -o -name '*.ir*' \) -print0 | tar --dereference --null -cf - -T -) | zstd -q -1 -T0 >"$part"
    else
        (cd "$2" && find bin lib -xtype f \( -path bin/lean -o -name '*.so*' -o -name '*.olean*' -o -name '*.ir*' \) -print0 | tar --dereference --null -cf - -T -) | gzip -1 >"$part"
    fi
    mv "$part" "$1"
    part=""
}

build_velvet_archive() {
    echo "Building Velvet. If the job times out, run once from the project root: srun --immediate=180 ${SLURM_CPU_PARTITION:+-p $SLURM_CPU_PARTITION }-c 8 --mem=20G -t 0-00:30 scripts/setup-env.sh true" >&2
    git init -q "$TMPDIR/velvet"
    git -C "$TMPDIR/velvet" fetch -q --depth 1 https://github.com/verse-lab/velvet.git "$2"
    git -C "$TMPDIR/velvet" checkout -q FETCH_HEAD
    (cd "$TMPDIR/velvet" && "$3/bin/lake" build -q Velvet)
    part=$(mktemp "$1.XXXXXXXX")
    tar -C "$TMPDIR/velvet/.lake/build/lib/lean" -cf - . | zstd -q -1 -T0 >"$part"
    mv "$part" "$1"
    part=""
}

valid_lean() {
    [ -f "$1/bin/lean" ] && [ -x "$1/bin/lean" ] && [ -f "$1/lib/lean/Init.olean" ]
}

ready_lean() {
    [ ! -L "$1" ] && [ -O "$1" ] && [ -f "$1/ready" ] && [ ! -L "$1/ready" ] && [ ! -L "$1/toolchains" ] && [ ! -L "$1/toolchains/$2" ] && valid_lean "$1/toolchains/$2"
}

safe_archive() {
    private_dir "${1%/*}"
    [[ ! -L $1 && (! -e $1 || (-f $1 && -O $1)) ]] || exit 75
}

fill_lean() (
    local archive=$1 src=$2 key=$3 tool=$4 mode=$5 velvet=${6:-} staging dest part=""
    staging=$(mktemp -d "$ELAN_HOME.XXXXXXXX")
    trap 'rm -rf ${staging:+"$staging"} ${part:+"$part"}' EXIT
    dest=$staging/toolchains/$key
    safe_archive "$archive"
    mkdir -p "$dest"
    [ -f "$archive" ] || build_lean_archive "$archive" "$src" "$tool" "$mode" >&2
    unpack_archive "$archive" "$dest" "$tool"
    if [ -n "$velvet" ]; then
        local velvet_archive=$CACHE/velvet/velvet-$velvet-$key.tar.zst
        safe_archive "$velvet_archive"
        [ -f "$velvet_archive" ] || build_velvet_archive "$velvet_archive" "$velvet" "$src" >&2
        unpack_archive "$velvet_archive" "$dest/lib/lean" zstd
    fi
    valid_lean "$dest" || exit 75
    touch "$staging/ready"
    mv -T -n "$staging" "$ELAN_HOME"
    [ ! -d "$staging" ] || exit 75
    staging=""
)

populate_lean() {
    local key=$1 velvet=$2 src=$3 mode=$4 pin=$5 archive_root archive_cmd archive_ext archive
    ready_lean "$ELAN_HOME" "$key" && return 0
    if [ -e "$ELAN_HOME" ]; then
        ELAN_HOME+=.repair
        ready_lean "$ELAN_HOME" "$key" && return 0
    fi
    [ ! -e "$ELAN_HOME" ] && [ ! -L "$ELAN_HOME" ] || exit 75
    if [ "$mode" = lean-only ]; then
        archive_root=$node_cache/archives
        private_dir "$archive_root"
    else
        archive_root=$CACHE
    fi
    archive_tool
    archive=$archive_root/lean/$key-v1.$archive_ext
    if [ ! -f "$archive" ] && { [ -z "$src" ] || ! valid_lean "$src"; }; then
        echo "Error: $pin is not installed. Run: elan toolchain install $pin" >&2
        exit 1
    fi
    fill_lean "$archive" "$src" "$key" "$archive_cmd" "$mode" "$velvet"
}

sync_lean() {
    local velvet=ce0dc5c4082dfbeecdeb035b1884866627a9b1f8
    local mode=${1:-full} toolchain_file=$harness_root/lean-toolchain pin key
    if [ "$mode" != lean-only ] && [ -f "$repo/lean-toolchain" ]; then
        toolchain_file=$repo/lean-toolchain
    fi
    pin=$(<"$toolchain_file")
    if [ "$#" -ge 3 ] && [ "$pin" != "$3" ]; then
        echo "Error: Lean pin changed to $pin. Expected $3." >&2
        exit 75
    fi
    key=${pin//\//--}
    key=${key//:/---}
    [ "$mode" != lean-only ] || velvet=""
    export ELAN_HOME=$node_cache/elan-$key${velvet:+-velvet-${velvet:0:12}}
    if ! ready_lean "$ELAN_HOME" "$key"; then
        [[ ! -L $ELAN_HOME && ! -L $ELAN_HOME.lock ]] || exit 75
        if ready_lean "$ELAN_HOME.repair" "$key"; then
            ELAN_HOME+=.repair
        else
            exec 9>"$ELAN_HOME.lock"
            flock 9
            populate_lean "$key" "$velvet" "${2-$HOME/.elan/toolchains/$key}" "$mode" "$pin"
            exec 9>&-
        fi
    fi
    if [ "$mode" = lean-only ]; then
        printf '%s\n' "$ELAN_HOME/toolchains/$key"
    fi
}

cpu_image() {
    local image=$CACHE/vllm-cpu-0.31.0.sif
    safe_archive "$image"
    if [ ! -f "$image" ]; then
        part=$(mktemp -d "$CACHE/vllm-cpu.XXXXXXXX")
        APPTAINER_CACHEDIR=$TMPDIR/cache apptainer pull "$part/image.sif" docker://vllm/vllm-openai-cpu:v0.31.0-x86_64
        mv -T -n "$part/image.sif" "$image"
    fi
    apptainer build --sandbox "$TMPDIR/cpu" "$image"
    cp "$(command -v bwrap)" "$TMPDIR/cpu/usr/bin/bwrap"
    mkdir -p "$TMPDIR/cpu"/{hf,deps,repo,elan,pyc,proc,sys,dev,tmp} "$TMPDIR/run" "$TMPDIR/pyc"
    if [ ! -x "$TMPDIR/cpu/usr/bin/python3" ]; then
        cp -a "$TMPDIR/cpu"/opt/uv/python/cpython-3.12.*/ "$TMPDIR/cpu/usr/lib/harness-python"
        ln -sf ../lib/harness-python/bin/python3 "$TMPDIR/cpu/usr/bin/python3"
    fi
}

cpu_vllm() {
    local cores
    cores=$(awk '/^Cpus_allowed_list:/ {print $2}' /proc/self/status)
    cd "$repo"
    private_dir "$HF_HOME"
    cpu_image
    export UV_PROJECT_ENVIRONMENT=$TMPDIR/cpu-venv
    uv export --locked --no-emit-project --prune vllm --prune peft >"$TMPDIR/requirements.txt"
    uv pip install --quiet --python-version 3.12 --target "$TMPDIR/deps" --no-deps -r "$TMPDIR/requirements.txt"
    trap - ERR
    bwrap --ro-bind "$TMPDIR/cpu" / \
        --dev-bind /dev /dev --proc /proc --ro-bind /sys /sys \
        --bind "$TMPDIR/run" /tmp --bind "$HF_HOME" /hf --ro-bind /etc/resolv.conf /etc/resolv.conf \
        --ro-bind "$TMPDIR/deps" /deps --ro-bind "$ELAN_HOME" /elan \
        --ro-bind "$repo" /repo --chdir /repo --clearenv \
        --bind "$TMPDIR/pyc" /pyc --setenv PYTHONPYCACHEPREFIX /pyc \
        --setenv PATH /opt/venv/bin:/usr/bin:/bin \
        --setenv PYTHONUNBUFFERED 1 --setenv HOME /tmp --setenv USER "$user_name" --setenv ELAN_HOME /elan \
        --setenv PYTHONPATH /repo:/deps --setenv HF_HOME /hf \
        --setenv OMP_NUM_THREADS "$OMP_NUM_THREADS" --setenv VLLM_CPU_OMP_THREADS_BIND "$cores" \
        --setenv VLLM_CPU_NUM_OF_RESERVED_CPU 0 \
        --setenv LD_PRELOAD /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4:/opt/venv/lib/libiomp5.so \
        "$@"
}

stage_lean() {
    trap_failures
    private_dir "$node_cache"
    sync_lean lean-only "$@"
}

main() {
    local harness_root repo user_name node_cache
    harness_root=$(dirname "$(dirname "$(readlink -f "$0")")")
    user_name=${USER:-$(id -un)}
    node_cache=${TINY_HARNESS_CACHE_DIR:-/tmp/tiny-harness-cache-$user_name}
    if [ "${1:-}" = --stage-lean ]; then
        shift
        stage_lean "$@"
        exit 0
    fi
    repo=$harness_root
    if [ -n "${TINY_HARNESS_PROJECT_ROOT:-}" ]; then
        [[ $TINY_HARNESS_PROJECT_ROOT == /* && -d $TINY_HARNESS_PROJECT_ROOT ]] || {
            echo "Error: TINY_HARNESS_PROJECT_ROOT must be an existing absolute directory: $TINY_HARNESS_PROJECT_ROOT" >&2
            exit 1
        }
        repo=$(readlink -f "$TINY_HARNESS_PROJECT_ROOT")
    fi
    require_slurm
    trap_failures
    cd "$repo"
    export_env
    private_dir "$CACHE"
    job_tmpdir
    private_dir "$node_cache"
    sync_lean
    if [[ ${1:-} == --cpu-vllm ]]; then
        shift
        cpu_vllm "$@"
        return
    fi
    sync_venv
    trap - ERR
    "$@"
}

main "$@"
