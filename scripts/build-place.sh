#!/usr/bin/env bash
# Where firemine's engines live: an engine is built beside the one in use and takes its place by a link (docs/multi-engine.md, "The two
# folders of an engine"). The scripts that build an engine at a pin read this file with `source` (scripts/build-llama.sh,
# build-llama-next.sh, build-llama-fm.sh, build-strata.sh, build-strata-q4.sh, build-strata-nemochonk.sh). Run on its own it does nothing,
# and a tree build (--tree) does not read it.
#
# A place is a name that everybody uses: the checkout of an engine's source (~/.cache/firemine/strata), a build of it (build-strata,
# build-llama/vulkan) or the Python environment that the server of a Strata engine runs in (~/.local/share/firemine/venv-strata). The name
# is a relative link to one of two folders beside it, <name>.a and <name>.b: one is in use, the other is the spare and holds the engine of
# before. A build is made in the spare, and the name leads there only when the build is finished. So a build that fails, or a machine that
# goes off, leaves the engine in use as it is; an engine that runs keeps its files; and the way back (--back) is a link and no compile.
#
# A folder keeps its name for ever, because the programs in it hold it as an absolute path (their RUNPATH). There is one exception, once
# for each name: until 2026-12-22 the scripts built in <name> itself, a real folder. At its first change that folder becomes <name>.a, and
# its programs, which hold <name>, find their libraries through the link whenever they are the engine in use.
#
# A script that reads this file sets REPO (the repository), CACHE (~/.cache/firemine), AGAIN (1: --again) and PARTS (the files, relative
# to the folder of a build, without which the build is not finished: the programs that the launcher starts and what it reads), and, after
# it has read it, VENV (the name of the engine's Python environment) when it makes one. Nothing here says how an engine is compiled: a flag
# belongs in the script of its engine, because the build's stamp has the digest of that script alone. tests/overgear/test_build_place.py
# runs these functions, tests/overgear/test_build_scripts.py the scripts.

# A step that fails in `folder="$(place_source ...)"` ends the run, as it does outside: without this, bash goes on inside `$(...)`.
shopt -s inherit_errexit
VENV=""   # never the caller's

# One pinned build at a time, whatever its engine. The lock is held until the script and the compilers that it started have ended. A script
# that needs the card too takes the lock of the card first, because it can wait for that one for hours.
place_lock() {
    command -v flock >/dev/null || { echo "error: flock is missing (sudo pacman -S util-linux)" >&2; exit 1; }
    mkdir -p "$CACHE"
    exec {PLACE_LOCK}>"$CACHE/build-place.lock"
    flock -n "$PLACE_LOCK" || { echo "error: another build script runs ($CACHE/build-place.lock)" >&2; exit 1; }
}

# place_in_use NAME: the folder that the name leads to, which is the name itself while it is a real folder. Nothing when there is none.
place_in_use() {
    local target
    if [[ -L "$1" ]]; then
        target="$(readlink "$1")"
        [[ "$target" == /* || "$1" != */* ]] || target="${1%/*}/$target"
        echo "$target"
    elif [[ -d "$1" ]]; then
        echo "$1"
    fi
}

# place_spare NAME: the other one of the two folders, never the one in use.
place_spare() {
    case "$(place_in_use "$1")" in
    "$1" | "$1.a") echo "$1.b" ;;
    *) echo "$1.a" ;;
    esac
}

# place_free FOLDER: ends the run when a process runs from the folder (its program or its working directory is there). An engine that was
# started before the last change of place still runs from what is the spare now. The server of a Strata engine has neither in its
# environment: it runs the system's Python in the checkout, and only the compiled files of its packages, which it has mapped, are there.
place_free() {
    local folder link target pid=""
    [[ -d "$1" ]] || return 0
    folder="$(realpath "$1")"
    while IFS=$'\t' read -r -d '' link target; do
        [[ "$target/" == "$folder/"* ]] || continue
        pid="${link#/proc/}"
        break
    done < <(find /proc -mindepth 2 -maxdepth 2 \( -name exe -o -name cwd \) -printf '%p\t%l\0' 2>/dev/null)
    if [[ -z "$pid" && -f "$1/pyvenv.cfg" ]]; then   # not of a checkout: a git that reads it has its packs mapped, and does not run from it
        link="$(grep -lsF " $folder/" /proc/[0-9]*/maps || true)"
        pid="${link#/proc/}"
    fi
    pid="${pid%%/*}"
    [[ -z "$pid" ]] || { echo "error: $1 is in use by process $pid ($(cat "/proc/$pid/comm" 2>/dev/null)): stop it, then run this again" >&2; exit 1; }
}

# ---------------------------------------------------------------- what a folder holds

# stamp_field FIELD TEXT: a string field (`"pin": "..."`) of the text of a build stamp. Nothing for one that is not there.
stamp_field() {
    if [[ "$2" =~ \"$1\":\ \"([^\"]*)\" ]]; then echo "${BASH_REMATCH[1]}"; fi
}

# place_content FOLDER: what the folder was made from, the pin and the digest of the patches on two lines: the record of a checkout, or
# the same two fields of a build's stamp. Both files are written last, so a folder that was not finished has neither.
place_content() {
    if [[ -f "$1/.git/firemine-source" ]]; then
        cat "$1/.git/firemine-source"
    elif [[ -f "$1/build-stamp.json" ]]; then
        stamp_field pin "$(<"$1/build-stamp.json")"
        stamp_field patches "$(<"$1/build-stamp.json")"
    fi
}

# place_newer FOLDER FILE: a file of the folder that is newer than FILE, or nothing. Git's files, what Python compiles for itself, what
# ctest writes when the tests of a build are run (its folder Testing) and the file that a stamp is written through do not count.
place_newer() {
    find "$1" \( -name .git -o -name __pycache__ -o -name Testing \) -prune -o ! -type d -newer "$2" ! -name build-stamp.json.new -print -quit
}

# place_touched FOLDER: a file of a finished folder that is newer than its record or its stamp, or nothing. Such a file was written by hand,
# and the folder does not hold what they say any more.
place_touched() {
    local written="$1/build-stamp.json"
    [[ ! -d "$1/.git" ]] || written="$1/.git/firemine-source"
    place_newer "$1" "$written"
}

# place_made FOLDER: when a finished build was made, to the minute. That is the time of its first program, because the stamp is written again
# when the name changes place. Nothing for a checkout.
place_made() {
    local made
    [[ -f "$1/build-stamp.json" ]] || return 0
    made="$(stat -c %y "$1/${PARTS[0]}" 2>/dev/null)" || return 0
    echo "${made:0:16}"
}

# place_known NAME BUILD...: gives a checkout of before the places, a real folder with no record, the record that the stamps of its builds
# prove: each build that is there has a stamp, all of one pin and one digest of patches, the pin is the checkout's HEAD, and no file of the
# checkout is newer than the newest stamp. Else it stays without one. BUILD... are all the builds of the checkout, also one that this run
# was not asked for.
place_known() {
    local name="$1" build content proved="" newest=""
    shift
    [[ -d "$name/.git" && ! -L "$name" && ! -s "$name/.git/firemine-source" ]] || return 0
    for build in "$@"; do
        [[ -d "$build" ]] || continue
        content="$(place_content "$build")"
        [[ -n "$content" && "$content" == "${proved:-$content}" ]] || return 0
        proved="$content"
        [[ -n "$newest" && "$newest" -nt "$build/build-stamp.json" ]] || newest="$build/build-stamp.json"
    done
    [[ -n "$proved" && "$(git -C "$name" rev-parse HEAD 2>/dev/null)" == "${proved%%$'\n'*}" ]] || return 0
    [[ -z "$(place_newer "$name" "$newest")" ]] || return 0
    printf '%s\n' "$proved" > "$name/.git/firemine-source"
}

# place_whole FOLDER: true when the parts of a build are there and those that are programs find every library, beside the program first (a
# build of before the places looks for its own under the name, which can lead to another pin's by now). Else the error output names the
# first one that is missing.
place_whole() {
    local part lost
    for part in "${PARTS[@]}"; do
        [[ -f "$1/$part" ]] || { echo "$1/$part is missing" >&2; return 1; }
        if lost="$({ LD_LIBRARY_PATH="$(dirname "$1/$part")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ldd "$1/$part" 2>&1 || true; } | grep 'not found')"; then
            printf '%s\n' "$1/$part does not find its libraries:" "$lost" >&2
            return 1
        fi
    done
}

# place_holds FOLDER STAMP_TEXT [OPTION=VALUE]: true when the folder holds the finished build of the stamp: the same pin, patches and
# script, no file newer than its own stamp, every part whole, and configured with the option (the HIP target, which no stamp has: a build
# for another card is another build). The tools are not compared: a new compiler builds nothing again by itself.
place_holds() {
    [[ -f "$1/build-stamp.json" ]] || return 1
    [[ "$(place_content "$1")" == "$(stamp_field pin "$2"; stamp_field patches "$2")" ]] || return 1
    [[ "$(stamp_field script "$(<"$1/build-stamp.json")")" == "$(stamp_field script "$2")" ]] || return 1
    [[ $# == 2 ]] || grep -qxE "${3%%=*}:[A-Z]+=${3#*=}" "$1/CMakeCache.txt" 2>/dev/null || return 1
    [[ -z "$(place_touched "$1")" ]] && place_whole "$1"
}

# ---------------------------------------------------------------- a run

# place_begin CHECKOUT BUILD...: the first step of every run, a build, --back or --python: the lock, what the run before may have left half
# done, and the record of a checkout of before the places. BUILD... are all the builds of the checkout.
place_begin() {
    local name
    place_lock
    for name in "$@" ${VENV:+"$VENV"}; do place_settle "$name"; done
    place_known "$@"
}

# place_label NAME: the name in a message, a build's without the repository before it.
place_label() {
    echo "${1#"$REPO/"}"
}

# place_ready NAME STAMP_TEXT [OPTION=VALUE]: true when there is nothing to compile for this build (`place_holds`). PLACE_FOLDER is then
# the folder that holds it: the one in use, or the spare of a run that was cut before the name changed. Else PLACE_FOLDER is the spare,
# where the build is to be made, and no process runs from it.
place_ready() {
    PLACE_FOLDER="$(place_in_use "$1")"
    if [[ "$AGAIN" == 0 ]] && place_holds "$PLACE_FOLDER" "${@:2}"; then
        echo "$(place_label "$1"): built from this pin, these patches and this script already (--again builds it all the same)"
        return 0
    fi
    PLACE_FOLDER="$(place_spare "$1")"
    if [[ "$AGAIN" == 0 ]] && place_holds "$PLACE_FOLDER" "${@:2}"; then return 0; fi
    place_free "$PLACE_FOLDER"
    return 1
}

# place_source NAME PIN UPSTREAM PATCHES_DIGEST PATCH...: prints the folder of a checkout at the pin with these patches: the one in use
# when its record says so, else the spare, which is made when its record says something else (--again: always the spare, always made). The
# one in use is never written. The record, .git/firemine-source, has the pin and the digest on two lines. It is removed before the
# checkout is touched and written last.
#
# The .git of a checkout is never deleted: the trees of code jobs and exams are git worktrees of it (overgear/trees.py). A checkout takes
# the commit from its own .git when that has it, else from the other checkout, else from the upstream.
place_source() {
    local name="$1" pin="$2" upstream="$3" digest="$4" in_use folder patch count=0
    shift 4
    in_use="$(place_in_use "$name")"
    for folder in "$in_use" "$(place_spare "$name")"; do
        if [[ "$AGAIN" == 0 && "$(place_content "$folder")" == "$pin"$'\n'"$digest" && -z "$(place_touched "$folder")" ]]; then
            echo "$folder"
            return
        fi
    done
    # `folder` is the spare now. What a line below says goes to the error output: the output of this function is the folder.
    place_free "$folder"
    rm -f "$folder/.git/firemine-source"
    if [[ ! "$(git -C "$folder" rev-parse --absolute-git-dir 2>/dev/null)" -ef "$folder/.git" ]]; then
        # It is no repository of its own, or a power-off emptied its HEAD: `git init` writes a HEAD that is missing and keeps the rest.
        if [[ -d "$folder/.git/objects" ]]; then rm -f "$folder/.git/HEAD"; else rm -rf "$folder"; fi
        mkdir -p "$folder"
        git -C "$folder" init -q
    fi
    rm -f "$folder/.git/index" "$folder"/.git/*.lock   # what a git that was killed left: every file is written again below
    if ! git -C "$folder" cat-file -e "$pin^{commit}" 2>/dev/null; then
        [[ -z "$in_use" || "$(git -C "$in_use" rev-parse HEAD 2>/dev/null)" != "$pin" ]] || upstream="$in_use"
        echo "fetching $pin from $upstream into $folder" >&2
        git -C "$folder" fetch -q --no-auto-maintenance --depth 1 "$upstream" "$pin"
    fi
    git -C "$folder" checkout -q -f "$pin"
    git -C "$folder" clean -q -f -d -x
    for patch in "$@"; do
        [[ -e "$patch" ]] || continue   # a glob that matched nothing is no patch
        git -C "$folder" apply --whitespace=nowarn "$patch" ||
            { echo "error: $patch does not apply to $(basename "$name") at $pin" >&2; exit 1; }
        count=$((count + 1))
    done
    echo "$folder is at $pin, patches applied: $count" >&2
    sync -f "$folder"
    printf '%s\n' "$pin" "$digest" > "$folder/.git/firemine-source"
    echo "$folder"
}

# place_stamp FOLDER STAMP_TEXT: the last step of a build in its folder. A build that is not whole ends the run. The stamp is written after
# everything else is on the disk: after a power-off, a stamp beside empty files would call them a finished build.
place_stamp() {
    place_whole "$1" || { echo "error: the build in $1 is not whole (above)" >&2; exit 1; }
    sync -f "$1"
    printf '%s\n' "$2" > "$1/build-stamp.json.new"
    mv "$1/build-stamp.json.new" "$1/build-stamp.json"
}

# place_finish NAME FOLDER [NAME FOLDER]...: the last step of a run: each name leads to its folder, first the checkout, last the environment. A
# name that leads there already is left alone. `since` of a stamp is the time from which its content is the engine in use: the time of
# this change, but for a content that is in use already. What is printed says of a build which of the two is in use now, by its date.
#
# A flavour of llama.cpp that changes and has a reference tool (scripts/build-ref-tool.sh) gets it made again. The tool is compiled against
# the headers of one commit and loads that commit's libraries. The old one goes first: its script leaves alone a tool that is newer than
# the library, and a library that comes back is older. No tool is better than a wrong one, so a failure is a warning: overgear's numerics
# name a tool that is missing, with its command.
place_finish() {
    local name folder in_use stamp what at made other
    local -a changes=() tools=()
    while (($#)); do
        name="$1" folder="$2" in_use="$(place_in_use "$1")"
        shift 2
        [[ "$in_use" != "$folder" ]] || continue
        changes+=("$name" "$folder")
        stamp="$folder/build-stamp.json"
        if [[ -f "$stamp" && "$(<"$stamp")" != "$(cat "$in_use/build-stamp.json" 2>/dev/null)" ]]; then
            sed 's/"since": "[^"]*"/"since": "'"$(date --iso-8601=seconds)"'"/' "$stamp" > "$stamp.new"
            mv "$stamp.new" "$stamp"
        fi
        what="${name#"$REPO/build-"}"
        if [[ -e "$REPO/build-ref-tool/$what/ref_tool" ]]; then
            rm -f "$REPO/build-ref-tool/$what/ref_tool"
            tools+=("$what")
        fi
    done
    place_change "${changes[@]}"
    for ((at = 0; at < ${#changes[@]}; at += 2)); do
        name="${changes[at]}" folder="${changes[at + 1]}"
        made="$(place_made "$folder")" other="$(place_made "$(place_spare "$name")")"
        echo "$(place_label "$name") leads to $(basename "$folder") now${made:+ (made on $made${other:+; the other one on $other})}"
    done
    for what in "${tools[@]}"; do
        "$REPO/scripts/build-ref-tool.sh" "${what%/*}" "${what#*/}" ||
            echo "warning: the reference tool of build-$what could not be made again (above): scripts/build-ref-tool.sh ${what%/*} ${what#*/}" >&2
    done
}

# place_back SCRIPT PATCH_DIR SOURCE NAME...: --back: leads the checkout SOURCE and the builds to the other folder of each, when that one is
# of the script's PIN= with the patches of the directory, untouched and whole. So after a build that was made again at the same pin it leads
# to the one of before, and the next time to the newer one again. A name whose other folder is not so stays where it is when the folder in
# use is of that pin with those patches; else it cannot go back, and then none changes. Nothing is compiled or fetched.
# The environment VENV goes with the checkout: it has to be of the packages of the one that is in use at the end.
place_back() {
    local stamp pin content name in_use spare why touched made what=checkout
    local -a changes=()
    stamp="$("${PYTHON:-python3}" -m firemine.build_stamp "$1" "$2")" ||
        { echo "error: the pin and the patches of $1 could not be read (above)" >&2; exit 1; }
    pin="$(stamp_field pin "$stamp")"
    content="$pin"$'\n'"$(stamp_field patches "$stamp")"
    for name in "${@:3}"; do
        in_use="$(place_in_use "$name")" spare="$(place_spare "$name")" why=""
        if [[ ! -d "$spare" ]]; then
            why="is not there"
        elif [[ -z "$(place_content "$spare")" ]]; then
            why="has no $([[ "$what" == build ]] && echo stamp || echo record), so nobody can say what it was made from"
        elif [[ "$(place_content "$spare")" != "$content" ]]; then
            why="is not of ${pin:0:12} with these patches"
        elif touched="$(place_touched "$spare")"; [[ -n "$touched" ]]; then
            why="was changed by hand ($(place_label "$touched") was written after it was made)"
        elif [[ "$what" == build ]] && ! place_whole "$spare"; then
            why="is not whole (above)"
        fi
        if [[ -z "$why" ]]; then
            changes+=("$name" "$spare")
        elif [[ "$(place_content "$in_use")" == "$content" ]]; then
            made="$(place_made "$in_use")"
            echo "$(place_label "$name") is of ${pin:0:12} with these patches already${made:+ (made on $made)}; the other $what $why"
        else
            echo "error: the other $what of $(place_label "$name") $why: there is nothing to go back to; run the script with no option to build it" >&2
            exit 1
        fi
        what=build
    done
    # Two checkouts of one pin with the same patches are the same source: when no build changes, the one in use stays as well. An --again that
    # failed in the build leaves two of them and one build.
    if [[ ${#changes[@]} == 2 && "${changes[0]}" == "$3" && "$(place_content "$(place_in_use "$3")")" == "$content" ]]; then changes=(); fi
    if [[ -n "$VENV" ]]; then
        local checkout
        checkout="$(place_in_use "$3")"
        [[ "${changes[0]:-}" != "$3" ]] || checkout="${changes[1]}"
        spare="$(place_back_python "$checkout/terminal/requirements.txt")"
        [[ -z "$spare" ]] || changes+=("$VENV" "$spare")
    fi
    place_finish "${changes[@]}"
}

# ---------------------------------------------------------------- the Python environment

# place_listed FOLDER LIST: true when the environment was made from this list of packages, by the digest in its record.
place_listed() {
    local digest
    [[ -s "$1/firemine-env.json" && -f "$2" ]] || return 1
    digest="$(sha256sum < "$2")"
    [[ "$(stamp_field requirements "$(<"$1/firemine-env.json")")" == "${digest%% *}" ]]
}

# place_packages FOLDER LIST: true when the environment lacks no package of the list: the launcher asks the same (firemine/system.py), and
# calls an engine broken for it. Else the error output names what is missing.
place_packages() {
    local lost
    if lost="$("${PYTHON:-python3}" -m firemine.system missing "$1/bin/python" "$2")"; then return 0; fi
    [[ -z "$lost" ]] || echo "$1 lacks ${lost//$'\n'/, }" >&2
    return 1
}

# place_python NAME LIST: makes the environment NAME in its spare, from the list of a checkout (upstream's terminal/requirements.txt), and
# sets PLACE_FOLDER to it. It is checked there: no package is missing, and the server of that checkout answers --help in it, for which it
# imports what it needs and starts no engine.
#
# The list pins versions, and on the day of a new Python the pinned ones may have no package for it: then the same packages are installed
# with no version. The record, firemine-env.json, has the digest of the list, the Python and which of the two it was ("pinned", "newest").
# It is there from the beginning with nothing in it, and written last. So a folder that was not finished has an empty one, and one with no
# record at all is an environment of before the places.
place_python() {
    local list="$2" server="${2%/*}/serve/server.py" versions=pinned digest version
    PLACE_FOLDER="$(place_spare "$1")"
    place_free "$PLACE_FOLDER"
    echo "making $PLACE_FOLDER from $list" >&2
    rm -rf "$PLACE_FOLDER"
    mkdir -p "$PLACE_FOLDER"
    : > "$PLACE_FOLDER/firemine-env.json"
    "${PYTHON:-python3}" -m venv "$PLACE_FOLDER"
    if ! "$PLACE_FOLDER/bin/python" -m pip install -q -r "$list"; then
        echo "the versions of $list cannot be installed (above): the same packages once more, with no version" >&2
        versions=newest
        sed -E 's/^([A-Za-z0-9][A-Za-z0-9._-]*(\[[^]]*\])?)[^;#]*/\1 /' "$list" > "$PLACE_FOLDER/requirements-newest.txt"
        "$PLACE_FOLDER/bin/python" -m pip install -q -r "$PLACE_FOLDER/requirements-newest.txt" ||
            { echo "error: the packages of $list cannot be installed (above)" >&2; exit 1; }
    fi
    place_packages "$PLACE_FOLDER" "$list" || { echo "error: $PLACE_FOLDER is not whole (above)" >&2; exit 1; }
    "$PLACE_FOLDER/bin/python" "$server" --help >/dev/null || { echo "error: $server does not start in $PLACE_FOLDER (above)" >&2; exit 1; }
    digest="$(sha256sum < "$list")"
    version="$("$PLACE_FOLDER/bin/python" -c 'import platform; print(platform.python_version())')"
    sync -f "$PLACE_FOLDER"
    printf '{"requirements": "%s", "python": "%s", "versions": "%s"}\n' "${digest%% *}" "$version" "$versions" > "$PLACE_FOLDER/firemine-env.json"
}

# place_renew SOURCE: --python: the environment VENV is made anew for the checkout in use, and nothing else changes. Like --back it needs no
# compiler, no ROCm and no HIP target: the update that took the packages away may have left those half done too.
place_renew() {
    local list
    list="$(place_in_use "$1")/terminal/requirements.txt"
    [[ -f "$list" ]] || { echo "error: there is no checkout: run the script with no option" >&2; exit 1; }
    place_python "$VENV" "$list"
    place_finish "$VENV" "$PLACE_FOLDER"
}

# place_environment LIST: a build's environment, before any name changes. PLACE_FOLDER is the folder of VENV that was made from this list
# and lacks nothing of it: the one in use, or the spare of a run that was cut and of the pin that comes back. Else it is made now.
place_environment() {
    for PLACE_FOLDER in "$(place_in_use "$VENV")" "$(place_spare "$VENV")"; do
        if place_listed "$PLACE_FOLDER" "$1" && place_packages "$PLACE_FOLDER" "$1"; then return 0; fi
    done
    place_python "$VENV" "$1"
}

# place_back_python LIST: the environment's part of --back, for the list of the checkout that comes back: prints the folder that VENV has to
# lead to, or nothing when it stays. An environment of before the places has no record. It is the one that the engine had then, so it comes
# back when the one in use is of another list, and it stays when the other one is of another list.
place_back_python() {
    local in_use spare why="is not of the packages of ${1%/terminal/requirements.txt}"
    in_use="$(place_in_use "$VENV")" spare="$(place_spare "$VENV")"
    if place_listed "$in_use" "$1"; then return 0; fi
    if place_listed "$spare" "$1" || [[ -d "$spare" && ! -e "$spare/firemine-env.json" ]]; then
        if place_packages "$spare" "$1"; then echo "$spare"; return 0; fi
        why="is not whole (above)"
    elif [[ -d "$in_use" && ! -e "$in_use/firemine-env.json" ]]; then
        return 0
    fi
    echo "error: the other environment of $VENV $why: there is nothing to go back to; run the script with no option to build it" >&2
    exit 1
}

# ---------------------------------------------------------------- the change

# place_change NAME FOLDER [NAME FOLDER]...: leads each name to its folder. The new links are made first, beside the names. Then the names
# change, one after the other with nothing between them.
place_change() {
    local name
    local -a names=()
    while (($#)); do
        if [[ "$(place_in_use "$1")" != "$2" ]]; then
            if [[ -d "$1" && ! -L "$1" && -e "$1.a" ]]; then   # a real folder is about to become <name>.a
                place_free "$1.a"
                rm -rf "$1.a"
            fi
            ln -sT "$(basename "$2")" "$1.new"
            names+=("$1")
        fi
        shift 2
    done
    for name in "${names[@]}"; do
        if [[ -d "$name" && ! -L "$name" ]]; then mv --exchange -T "$name.new" "$name"; else mv -T "$name.new" "$name"; fi
    done
    for name in "${names[@]}"; do place_settle "$name"; done
}

# place_settle NAME: finishes a change. A real folder that had the name itself, and was exchanged with the link, becomes the free one of the
# two folders, and the trees made from it learn its new path. Every run begins with this, because the one before may have been cut
# anywhere. A link that was never put in place is removed.
place_settle() {
    if [[ -L "$1.new" ]]; then
        rm -f "$1.new"
    elif [[ -d "$1.new" ]]; then
        mv -T "$1.new" "$(place_spare "$1")"
    fi
    place_trees "$1"
}

# place_trees NAME: a tree made from a checkout holds the path of the checkout's .git in a file, and the checkout that was a real folder
# has another path since its first change. Each tree that still holds the old path gets the new one. This is what `git worktree repair`
# writes, but that command takes every tree the checkout has a record of, also one that was deleted without git and whose path is the tree
# of another repository now.
place_trees() {
    local old folder record tree id
    old="$(realpath -m "$(dirname "$1")")/$(basename "$1")/.git/worktrees"
    for folder in "$1.a" "$1.b"; do
        for record in "$folder"/.git/worktrees/*/gitdir; do
            [[ -f "$record" ]] || continue
            tree="$(<"$record")"
            id="$(basename "$(dirname "$record")")"
            [[ -f "$tree" && "$(<"$tree")" == "gitdir: $old/$id" ]] || continue
            echo "gitdir: $(realpath "$folder")/.git/worktrees/$id" > "$tree.new"
            mv "$tree.new" "$tree"
        done
    done
}
