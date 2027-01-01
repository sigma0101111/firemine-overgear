#!/usr/bin/env bash
# Install the makers' programs: torch for the processors and transformers, in an environment of their own. overgear's judge (overgear/archjudge.py) runs them in a closed box, as the reference for an engine that overgear wrote.
#
#   scripts/build-arch-env.sh                          the packages of scripts/arch-env.txt, each at its version there
#   scripts/build-arch-env.sh --transformers N.N.N     and one more official release of transformers with what it asks for (torch and numpy stay the pinned ones), for a model whose program the pinned release does not have
#   scripts/build-arch-env.sh --stamp                  install nothing: only write STAMP.json for an environment that is there
#
# It is ${XDG_DATA_HOME:-~/.local/share}/firemine/venv-arch, and another release is in its folder releases/N.N.N. Only wheels are installed, so no program of a package runs while it is. The interpreter is Python 3.14, the one that
# the pinned wheels were measured with: the system's while the system has it, and one that uv fetches after that. STAMP.json is written last. It names the list that the environment was made from, and for each release of
# transformers its causal classes by model_type:
#
#   {"pins": <sha256 of scripts/arch-env.txt>, "releases": {"5.26.0": {"path": null, "classes": {"llama": "LlamaForCausalLM", ...}}, "4.57.6": {"path": "releases/4.57.6", ...}}}
#
# With its stamp there, and an interpreter that still runs, nothing is done. Another list makes the environment again, without the releases that were added to the old one. A release that cannot be installed, or that does not run
# with the pinned torch, is an error of one line, and what was there before stays as it was.
set -euo pipefail

PYTHON_VERSION=3.14
TORCH_INDEX=https://download.pytorch.org/whl/cpu

RELEASE=""
STAMP_ONLY=0
while [[ $# -gt 0 ]]; do
    case "$1" in
    --transformers)
        RELEASE="${2:-}"   # it may come out of a stranger's config.json: three numbers, and nothing else that an installer would read
        [[ "$RELEASE" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "error: --transformers takes a version of three numbers, such as 4.57.6" >&2; exit 2; }
        shift 2 ;;
    --stamp) STAMP_ONLY=1; shift ;;
    *) echo "error: unknown option $1" >&2; exit 2 ;;
    esac
done

LIST="$(cd "$(dirname "$0")" && pwd)/arch-env.txt"
VENV="${XDG_DATA_HOME:-$HOME/.local/share}/firemine/venv-arch"

# write_stamp: STAMP.json for what is in the environment now, once its packages are those of the list. The classes of a release that the old stamp has are not read again: that takes an import of torch.
write_stamp() {
    "$VENV/bin/python" - "$LIST" "$VENV" <<'EOF'
import hashlib, json, os, subprocess, sys
from importlib import metadata

READ = """
import json
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as names
print(json.dumps({kind: name if isinstance(name, str) else name[0] for kind, name in names.items()}))
"""
listed, home = sys.argv[1:]
with open(listed, "rb") as stream:
    data = stream.read()
pins, wanted = hashlib.sha256(data).hexdigest(), dict(line.split("==") for line in data.decode().splitlines() if line and not line.startswith("#"))


def installed(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return "nothing"


def classes(version, path):
    done = subprocess.run([os.path.join(home, "bin", "python"), "-c", READ], env={**os.environ, "PYTHONPATH": os.path.join(home, path) if path else ""}, capture_output=True, text=True)
    if done.returncode:
        sys.exit("error: transformers %s does not run here: %s" % (version, (done.stderr.strip() or "exit code %d" % done.returncode).splitlines()[-1]))
    return json.loads(done.stdout.splitlines()[-1])


wrong = ["%s %s (there is %s)" % (name, version, installed(name)) for name, version in wanted.items() if installed(name) != version]
if wrong:
    sys.exit("error: the environment %s is not what %s says: it wants %s" % (home, listed, ", ".join(wrong)))
stamp, releases = os.path.join(home, "STAMP.json"), {}
try:
    with open(stamp) as stream:
        old = json.load(stream)
except FileNotFoundError:
    old = {}
known = old["releases"] if old.get("pins") == pins else {}
extra = os.path.join(home, "releases")
for version, path in [(wanted["transformers"], None)] + [(name, "releases/" + name) for name in sorted(os.listdir(extra) if os.path.isdir(extra) else []) if not name.endswith(".new")]:
    releases[version] = {"path": path, "classes": known[version]["classes"] if version in known else classes(version, path)}
with open(stamp + ".new", "w") as stream:
    json.dump({"pins": pins, "releases": releases}, stream, indent=1)
os.replace(stamp + ".new", stamp)
print("the makers' programs are ready in %s: transformers %s" % (home, ", ".join(releases)))
EOF
}

# in_stamp WORDS: whether the environment has its stamp, made from the list as it is now, with these words in it.
in_stamp() { [[ -x "$VENV/bin/python" ]] && grep -qsF "\"pins\": \"$(sha256sum "$LIST" | cut -d' ' -f1)\"" "$VENV/STAMP.json" && grep -qF "$1" "$VENV/STAMP.json"; }

install() { uv pip install --python "$VENV/bin/python" --compile-bytecode "$@"; }   # with the bytecode: a box cannot write it, and would compile all of torch at every step

if [[ $STAMP_ONLY == 1 ]]; then
    write_stamp
    exit 0
fi
command -v uv >/dev/null || { echo "error: uv is missing (sudo pacman -S uv)" >&2; exit 1; }
if ! in_stamp '"releases"'; then
    uv venv --clear --python "$PYTHON_VERSION" "$VENV"
    install --no-deps --only-binary :all: --index-url "$TORCH_INDEX" "$(grep '^torch==' "$LIST")"
    install --no-deps --only-binary :all: -r "$LIST"   # torch is there already, at the version of the list
    write_stamp
fi
if [[ -n "$RELEASE" ]] && ! in_stamp "\"$RELEASE\": {"; then
    PLACE="$VENV/releases/$RELEASE"
    for left in "$VENV"/releases/*; do   # what a run that was cut left without its stamp: one that does not run would fail every release after it
        [[ ! -e "$left" ]] || in_stamp "\"$(basename "$left")\": {" || rm -rf "$left"
    done
    if ! SAID="$(install --target "$PLACE.new" --only-binary :all: --excludes <(printf 'torch\nnumpy\n') "transformers==$RELEASE" 2>&1)"; then
        rm -rf "$PLACE.new"
        echo "error: transformers $RELEASE does not install: $(tr -s '[:space:]' ' ' <<<"$SAID" | sed -E 's/.*(.{600})$/\1/')" >&2
        exit 1
    fi
    mv "$PLACE.new" "$PLACE"
    write_stamp || { rm -rf "$PLACE"; exit 1; }   # the next release must not find it there
fi
