#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
build_dir="${CUCPSZ_BUILD_DIR:-${repo_root}/build}"
build_type="${CUCPSZ_BUILD_TYPE:-Release}"
parallel="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"

cmake \
  -S "${repo_root}" \
  -B "${build_dir}" \
  -DCMAKE_BUILD_TYPE="${build_type}" \
  "$@"

cmake \
  --build "${build_dir}" \
  --parallel "${parallel}" \
  --target \
    cpszg_2d \
    cpszg_2d_online \
    decpszg_2d \
    decpszg_2d_online \
    verify_cpszg_2d \
    test_online_cp_reference
