#!/usr/bin/env bash

: "Adapted for portable standalone Lean toolchain staging."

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
        echo "Error: $1 is not a directory owned by ${USER:-$(id -un)}" >&2
        exit 75
    fi
    chmod 700 "$1"
)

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

pack_lean() {
    local archive=$1 src=$2 tool=$3 part
    part=$(mktemp "$archive.XXXXXXXX")
    trap 'rm -f ${part:+"$part"}' RETURN
    if [ "$tool" = zstd ]; then
        (cd "$src" && find bin lib -xtype f \( -path bin/lean -o -name '*.so*' -o -name '*.olean*' -o -name '*.ir*' \) -print0 | tar --dereference --null -cf - -T -) | zstd -q -1 >"$part"
    else
        (cd "$src" && find bin lib -xtype f \( -path bin/lean -o -name '*.so*' -o -name '*.olean*' -o -name '*.ir*' \) -print0 | tar --dereference --null -cf - -T -) | gzip -1 >"$part"
    fi
    mv "$part" "$archive"
    part=""
}

unpack_lean() {
    local archive=$1 dest=$2 tool=$3
    if [ "$tool" = zstd ]; then
        zstd -q -d -c "$archive" | tar -C "$dest" -xf -
    else
        gzip -d -c "$archive" | tar -C "$dest" -xf -
    fi
}

fill_lean() (
    local archive=$1 src=$2 key=$3 tool=$4 staging dest
    staging=$(mktemp -d "$elan_home.XXXXXXXX")
    trap 'rm -rf ${staging:+"$staging"}' EXIT
    dest=$staging/toolchains/$key
    safe_archive "$archive"
    mkdir -p "$dest"
    [ -f "$archive" ] || pack_lean "$archive" "$src" "$tool" >&2
    unpack_lean "$archive" "$dest" "$tool"
    valid_lean "$dest" || exit 75
    touch "$staging/ready"
    mv -T -n "$staging" "$elan_home"
    [ ! -d "$staging" ] || exit 75
    staging=""
)

populate_lean() {
    local key=$1 src=$2 pin=$3 cache tool ext archive
    ready_lean "$elan_home" "$key" && return 0
    if [ -e "$elan_home" ]; then
        elan_home+=.repair
        ready_lean "$elan_home" "$key" && return 0
    fi
    [ ! -e "$elan_home" ] && [ ! -L "$elan_home" ] || exit 75
    cache=$node_cache/archives
    private_dir "$cache"
    if command -v zstd >/dev/null 2>&1; then
        tool=zstd
        ext=tar.zst
    else
        tool=gzip
        ext=tar.gz
    fi
    archive=$cache/lean/$key-v1.$ext
    if [ ! -f "$archive" ] && { [ -z "$src" ] || ! valid_lean "$src"; }; then
        echo "Error: $pin is not installed. Run: elan toolchain install $pin" >&2
        exit 1
    fi
    fill_lean "$archive" "$src" "$key" "$tool"
}

main() {
    trap_failures
    if [ "${1:-}" = --stage-lean ]; then
        shift
    fi
    local pkg_dir pin key node_cache elan_home
    pkg_dir=$(dirname "$(readlink -f "$0")")
    pin=$(<"$pkg_dir/lean-toolchain")
    if [ "$#" -ge 2 ] && [ "$pin" != "$2" ]; then
        echo "Error: Lean pin changed to $pin. Expected $2." >&2
        exit 75
    fi
    key=${pin//\//--}
    key=${key//:/---}
    node_cache=${TINY_HARNESS_CACHE_DIR:-/tmp/tiny-harness-cache-${USER:-$(id -un)}}
    private_dir "$node_cache"
    elan_home=$node_cache/elan-$key
    if ! ready_lean "$elan_home" "$key"; then
        [[ ! -L $elan_home && ! -L $elan_home.lock ]] || exit 75
        if ready_lean "$elan_home.repair" "$key"; then
            elan_home+=.repair
        else
            exec 9>"$elan_home.lock"
            flock 9
            populate_lean "$key" "${1-$HOME/.elan/toolchains/$key}" "$pin"
            exec 9>&-
        fi
    fi
    printf '%s\n' "$elan_home/toolchains/$key"
}

main "$@"
