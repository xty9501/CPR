#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
ftk_source="${repo_root}/external/ftk"
ftk_build="${ftk_source}/build"
ftk_install="${ftk_source}/install"
parallel="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"

if [[ ! -f "${ftk_source}/CMakeLists.txt" ]]; then
  echo "FTK source is missing at ${ftk_source}." >&2
  echo "Clone or vendor FTK there before running this script." >&2
  exit 1
fi

cmake \
  -S "${ftk_source}" \
  -B "${ftk_build}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="${ftk_install}"

cmake --build "${ftk_build}" --parallel "${parallel}"
cmake --install "${ftk_build}"
