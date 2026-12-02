#!/bin/sh
set -eu

if [ "$#" -eq 0 ]; then
    exec vllm serve --help
fi

case "$1" in
    -*)
        exec vllm serve "$@"
        ;;
esac

model="$1"
shift
exec vllm serve "$model" \
    --reasoning-parser hy_v4 \
    --enable-auto-tool-choice --tool-call-parser hy_v4 \
    "$@"
