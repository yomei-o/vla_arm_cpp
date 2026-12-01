#!/bin/sh
# WASM をビルドして docs/vla.js（wasm 埋め込みの 1 ファイル）を作る。
set -e
cd "$(dirname "$0")"
EMSDK=${EMSDK:-/c/prog/emsdk/emsdk}
export EM_CONFIG="$EMSDK/.emscripten"
EMCC="$EMSDK/upstream/emscripten/em++.exe"
"$EMCC" -O3 -msimd128 -std=c++17 -Icpp -Icpp/third_party cpp/wasm_api.cpp -o docs/vla.js \
  -sSINGLE_FILE=1 -sMODULARIZE=1 -sEXPORT_NAME=VlaModule -sALLOW_MEMORY_GROWTH=1 \
  -sINITIAL_MEMORY=256MB -sMAXIMUM_MEMORY=4GB -sENVIRONMENT=web,worker,node \
  -sEXPORTED_FUNCTIONS=_vla_new_scene,_vla_scene,_vla_set_item,_vla_put,_vla_grasp,_vla_render,_vla_load_weights,_vla_load_policy,_vla_observe,_vla_text_buf,_vla_act,_vla_load_text_weights,_vla_load_tokenizer,_vla_tokenize,_vla_rows_buf,_vla_encode_rows,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=HEAPU8,HEAPF32,UTF8ToString
ls -la docs/vla.js
