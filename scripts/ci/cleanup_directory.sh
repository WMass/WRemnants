#!/bin/bash

# Keep the $2 newest top-level folders under $1 on EOS and delete the rest
# (recursively).
#
# Entry names and dir/file detection use structured xrdfs interfaces only:
#   * `xrdfs ls` (without -l) prints one absolute path per line - there is no
#     column layout left to change, and names with spaces are safe.
#   * `xrdfs stat -q IsDir <entry>` exits 0 iff <entry> is a directory and 55
#     iff it is not; any other status is a real stat failure (auth/network)
#     and aborts - errors are never silently treated as "not a dir".
# The keep-newest-N selection is the only remaining text dependency: xrdfs has no
# sort-by-time and stat has no machine-readable output, so the mtime comes from the
# *labeled* `MTime:` line of `xrdfs stat` and is converted to epoch. If the label
# ever disappears the sort key goes empty and the script fails loudly instead of
# deleting an arbitrary set.
#
# Every xrdfs listing/deletion status is checked: a failed `ls`, `rm` or `rmdir`
# is reported on stderr and makes the script exit nonzero.

EOS_URL="root://eosuser.cern.ch//"
fail=0

# is_dir <entry>: 0 = directory, 1 = not a directory (xrdfs rc 55),
# 2 = stat failure.
is_dir() {
    local rc
    xrdfs "$EOS_URL" stat -q IsDir "$1" >/dev/null 2>&1
    rc=$?
    case "$rc" in
        0)  return 0 ;;
        55) return 1 ;;
        *)
            echo "ERROR: xrdfs stat -q IsDir failed (rc=$rc) on $1" >&2
            return 2
            ;;
    esac
}

mtime_epoch() {
    local m
    m=$(xrdfs "$EOS_URL" stat "$1" 2>/dev/null | sed -n 's/^MTime:[[:space:]]*//p' | head -n 1)
    if [ -z "$m" ]; then
        echo "ERROR: could not read MTime of $1" >&2
        return 1
    fi
    date -d "$m" +%s
}

# ls_dir <folder>: print one entry per line; return nonzero if the listing
# failed, so an unreachable folder can never look like an empty one.
ls_dir() {
    local listing
    if ! listing=$(xrdfs "$EOS_URL" ls "$1"); then
        echo "ERROR: xrdfs ls failed on $1" >&2
        return 1
    fi
    printf '%s\n' "$listing"
}

delete_recursive() {
    local folder="$1"
    local entry rc listing

    if ! listing=$(ls_dir "$folder"); then
        fail=1
        return 1
    fi
    while IFS= read -r entry; do
        [ -z "$entry" ] && continue
        is_dir "$entry"
        rc=$?
        if [ "$rc" -eq 2 ]; then
            fail=1
            return 1
        fi
        if [ "$rc" -eq 0 ]; then
            delete_recursive "$entry"
            if ! xrdfs "$EOS_URL" rmdir "$entry"; then
                echo "ERROR: xrdfs rmdir failed on $entry" >&2
                fail=1
            fi
        else
            if ! xrdfs "$EOS_URL" rm "$entry"; then
                echo "ERROR: xrdfs rm failed on $entry" >&2
                fail=1
            fi
        fi
    done <<< "$listing"
}

if [ -z "$1" ] || [ -z "$2" ] || ! [[ "$2" =~ ^[0-9]+$ ]]; then
    echo "usage: $0 <eos-folder> <keep-n>" >&2
    exit 1
fi
folder="$1"
# Normalize keep-n; this also disarms bash octal parsing of e.g. "08".
keep=$((10#$2))

is_dir "$folder"
rc=$?
if [ "$rc" -ne 0 ]; then
    if [ "$rc" -eq 1 ]; then
        echo "ERROR: $folder is not a directory on EOS" >&2
    else
        echo "ERROR: could not stat $folder on EOS" >&2
    fi
    exit 1
fi

# epoch<TAB>path for every top-level directory, sorted newest first.
keep_list=$(mktemp)
trap 'rm -f "$keep_list"' EXIT
if ! listing=$(ls_dir "$folder"); then
    exit 1
fi
while IFS= read -r entry; do
    [ -z "$entry" ] && continue
    is_dir "$entry"
    rc=$?
    if [ "$rc" -eq 2 ]; then
        exit 1
    elif [ "$rc" -eq 1 ]; then
        continue
    fi
    epoch=$(mtime_epoch "$entry") || exit 1
    printf '%s\t%s\n' "$epoch" "$entry" >> "$keep_list"
done <<< "$listing"
sort -t "$(printf '\t')" -k1,1nr -o "$keep_list" "$keep_list"

# Everything below the keep-newest-N cut goes away. The loop reads from a
# process substitution (not a pipeline) so it runs in the current shell and
# per-entry failures accumulate in $fail.
while IFS=$'\t' read -r _ entry; do
    [ -z "$entry" ] && continue
    delete_recursive "$entry"
    if ! xrdfs "$EOS_URL" rmdir "$entry"; then
        echo "ERROR: xrdfs rmdir failed on $entry" >&2
        fail=1
    fi
done < <(tail -n "+$((keep + 1))" "$keep_list")

exit "$fail"
