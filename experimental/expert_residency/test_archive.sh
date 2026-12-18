#!/bin/sh
set -eu
src=${1:?supply the directory of patched native reader sources}
kit=$(dirname "$0")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
c++ -std=c++17 -O2 "$kit/plan.cpp" -o "$work/plan"
flags=""
if grep -q LAMQ_EXPERT_ON_DEMAND "$src/native_qwen4_cold.c"; then flags="-DTEST_DEMAND"; fi
clang $flags -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined -I"$src" -I"$kit" \
 "$kit/test_archive.c" "$src/native_qwen4_cold.c" -o "$work/test"
(cd "$work" && ./test)
