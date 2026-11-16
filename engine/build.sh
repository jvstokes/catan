#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
CXX=${CXX:-c++}
ARCH_FLAG="-mcpu=native"
if ! echo 'int main(){}' | $CXX $ARCH_FLAG -x c++ - -o /dev/null 2>/dev/null; then ARCH_FLAG="-march=native"; fi
$CXX -O3 $ARCH_FLAG -std=c++17 -shared -fPIC -fvisibility=hidden -Wall -Wextra -Wno-unused-parameter \
  -o libcatan.so catan.cpp -lpthread "$@"
echo "built $(pwd)/libcatan.so"
