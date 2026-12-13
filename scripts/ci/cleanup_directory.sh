#!/bin/bash

# Keep the $2 newest top-level folders under $1 on EOS and delete the rest
# (recursively).
#
# Entry names and dir/file detection use structured xrdfs interfaces only:
#   * `xrdfs ls` (without -l) prints one absolute path per line - there is no
#     column layout left to change, and names with spaces are safe.
#   * `xrdfs stat -q IsDir <entry>` exits 0 iff <entry> is a directory
#     (55 otherwise) - no mode-character or 'grep ^d' parsing.
# The keep-newest-N selection is the only remaining text dependency: xrdfs has no
# sort-by-time and stat has no machine-readable output, so the mtime comes from the
# *labeled* `MTime:` line of `xrdfs stat` and is converted to epoch. If the label
# ever disappears the sort key goes empty and the script fails loudly instead of
# deleting an arbitrary set.

EOS_URL="root://eosuser.cern.ch//"

is_dir() {
    xrdfs "$EOS_URL" stat -q IsDir "$1" >/dev/null 2>&1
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

delete_recursive() {
    local folder="$1"
    local entry

    while IFS= read -r entry; do
        [ -z "$entry" ] && continue
        if is_dir "$entry"; then
            delete_recursive "$entry"
            xrdfs "$EOS_URL" rmdir "$entry"
        else
            xrdfs "$EOS_URL" rm "$entry"
        fi
    done < <(xrdfs "$EOS_URL" ls "$folder")
}

if [ -z "$1" ] || [ -z "$2" ] || ! [[ "$2" =~ ^[0-9]+$ ]]; then
    echo "usage: $0 <eos-folder> <keep-n>" >&2
    exit 1
fi
folder="$1"
keep="$2"

if ! is_dir "$folder"; then
    echo "ERROR: $folder is not a directory on EOS" >&2
    exit 1
fi

# epoch<TAB>path for every top-level directory, sorted newest first.
keep_list=$(mktemp)
trap 'rm -f "$keep_list"' EXIT
while IFS= read -r entry; do
    [ -z "$entry" ] && continue
    is_dir "$entry" || continue
    epoch=$(mtime_epoch "$entry") || exit 1
    printf '%s\t%s\n' "$epoch" "$entry" >> "$keep_list"
done < <(xrdfs "$EOS_URL" ls "$folder")
sort -t "$(printf '\t')" -k1,1nr -o "$keep_list" "$keep_list"

# Everything below the keep-newest-N cut goes away.
tail -n "+$((keep + 1))" "$keep_list" | while IFS=$'\t' read -r _ entry; do
    [ -z "$entry" ] && continue
    delete_recursive "$entry"
    xrdfs "$EOS_URL" rmdir "$entry"
done
