#!/usr/bin/env bash
# own_part.sh LLAMA_CHECKOUT BUILD_DIR OUT_DIR NAME   llama's library with one architecture more, `fm-NAME`, whose file is OUT_DIR/fm-NAME.cpp: OUT_DIR/libllama.so.1, linked against the ggml of the build.
# The first run compiles every file of the library, because the new line of fm-archs.def is in a header that all of them read (229 files: 3 min 16 s of processor time on 2026-12-22). The next ones compile the one file that
# changed. The checkout and the build are only read.
set -euo pipefail
L=$1 B=$2 out=$3 name=$4
id=${name//-/_}
flags="-DGGML_BACKEND_SHARED -DGGML_SHARED -DGGML_USE_CPU -DGGML_USE_VULKAN -DLLAMA_BUILD -DLLAMA_SHARED -Dllama_EXPORTS -I$out/src -I$L/ggml/include -I$B/src -I$L/include -O3 -DNDEBUG -fPIC -std=c++17 -w -fdiagnostics-color=never"
rm -f "$out/libllama.so.1"
if [[ ! -e "$out/objects.whole" ]]; then
    rm -rf "$out/src" "$out/objects"
    mkdir "$out/objects"
    cp -r "$L/src" "$out/src"
    printf 'FM_ARCH(FM_%s, "fm-%s", llama_model_fm_%s)\n' "${id^^}" "$name" "$id" >> "$out/src/models/fm-archs.def"
    export flags out
    { ls "$out"/src/*.cpp "$out"/src/models/*.cpp; } | xargs -P 4 -I{} bash -c 'f={}; g++ $flags -c "$f" -o "$out/objects/$(echo "${f##*/src/}" | tr / _).o"'
    touch "$out/objects.whole"
fi
cp "$out/fm-$name.cpp" "$out/src/models/fm-$name.cpp"
g++ $flags -c "$out/src/models/fm-$name.cpp" -o "$out/objects/models_fm-$name.cpp.o"
g++ -shared -fPIC -Wl,-soname,libllama.so.1 -o "$out/libllama.so.1" "$out"/objects/*.o "$B"/bin/libggml.so "$B"/bin/libggml-cpu.so "$B"/bin/libggml-vulkan.so "$B"/bin/libggml-base.so -Wl,-rpath,"$B/bin"
