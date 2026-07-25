#!/usr/bin/env bash

set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd -- "${script_dir}/.." && pwd)"
external_dir="${repo_root}/external"
ftk_source="${external_dir}/ftk"
ftk_repository="${FTK_REPOSITORY:-https://github.com/lxAltria/ftk.git}"
ftk_commit="${FTK_COMMIT:-78c1e80aa71b52f852eacfdbcea44129e62f3641}"
build_dir="${CUCPSZ_BUILD_DIR:-${repo_root}/build}"
build_type="${CUCPSZ_BUILD_TYPE:-Release}"
parallel="${CMAKE_BUILD_PARALLEL_LEVEL:-8}"
cuda_architectures="${CUCPSZ_CUDA_ARCHITECTURES:-70;75;80;86}"

usage()
{
  cat <<'EOF'
Usage: ./scripts/bootstrap_and_build.sh

Creates or initializes external/ftk, builds and installs FTK, configures
cpSZ-GPU, and builds every default target.

Optional environment variables:
  CUDACXX                       Path to nvcc
  CUCPSZ_NVCOMP_ROOT           Root of the nvCOMP installation
  CUCPSZ_ZSTD_ROOT             Root of a zstd installation
  CUCPSZ_ZSTD_DIR              Directory containing zstdConfig.cmake
  CUCPSZ_CUDA_ARCHITECTURES    CUDA architectures (default: 70;75;80;86)
  CUCPSZ_BUILD_DIR             Main build directory (default: ./build)
  CUCPSZ_BUILD_TYPE            CMake build type (default: Release)
  CMAKE_BUILD_PARALLEL_LEVEL   Parallel build jobs (default: 8)
  FTK_REPOSITORY               FTK Git URL
  FTK_COMMIT                   FTK commit used for a new clone
EOF
}

die()
{
  echo "error: $*" >&2
  exit 1
}

case "${1:-}" in
  "")
    ;;
  -h|--help)
    usage
    exit 0
    ;;
  *)
    usage >&2
    die "unknown argument: $1"
    ;;
esac

command -v cmake >/dev/null 2>&1 || die "cmake was not found on PATH"
command -v git >/dev/null 2>&1 || die "git was not found on PATH"

mkdir -p "${external_dir}"

if [[ ! -f "${ftk_source}/CMakeLists.txt" ]]; then
  if git -C "${repo_root}" submodule status external/ftk >/dev/null 2>&1; then
    echo "Initializing FTK submodule..."
    git -C "${repo_root}" submodule update --init external/ftk
  else
    if [[ -d "${ftk_source}" ]] &&
       [[ -n "$(find "${ftk_source}" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
      die "${ftk_source} exists but is not a usable FTK source tree"
    fi

    echo "Cloning FTK into ${ftk_source}..."
    git clone "${ftk_repository}" "${ftk_source}"
    git -C "${ftk_source}" checkout "${ftk_commit}"
  fi
else
  echo "Using existing FTK source at ${ftk_source}"
fi

cuda_compiler="${CUDACXX:-}"
if [[ -z "${cuda_compiler}" ]] && command -v nvcc >/dev/null 2>&1; then
  cuda_compiler="$(command -v nvcc)"
fi
if [[ -z "${cuda_compiler}" ]] &&
   [[ -x /usr/local/apps/cuda/12.6.2/bin/nvcc ]]; then
  cuda_compiler="/usr/local/apps/cuda/12.6.2/bin/nvcc"
fi
if [[ -z "${cuda_compiler}" ]] || [[ ! -x "${cuda_compiler}" ]]; then
  die "nvcc was not found; set CUDACXX=/path/to/nvcc"
fi

nvcomp_root="${CUCPSZ_NVCOMP_ROOT:-${NVCOMP_ROOT:-}}"
if [[ -z "${nvcomp_root}" ]]; then
  [[ -n "${HOME:-}" ]] || die "HOME is unset; set CUCPSZ_NVCOMP_ROOT"
  nvcomp_root="${HOME}/.local/nvcomp-cu12/nvidia/libnvcomp"
fi
if [[ ! -f "${nvcomp_root}/include/nvcomp/ans.hpp" ]]; then
  die "nvCOMP headers were not found under ${nvcomp_root}; set CUCPSZ_NVCOMP_ROOT"
fi
if [[ ! -f "${nvcomp_root}/lib64/libnvcomp.so.5" ]] &&
   [[ ! -f "${nvcomp_root}/lib64/libnvcomp.so" ]]; then
  die "the nvCOMP library was not found under ${nvcomp_root}/lib64"
fi

zstd_dir="${CUCPSZ_ZSTD_DIR:-}"
zstd_root="${CUCPSZ_ZSTD_ROOT:-${ZSTD_ROOT:-}}"
conda_base=""
if command -v conda >/dev/null 2>&1; then
  conda_base="$(conda info --base 2>/dev/null || true)"
fi
for zstd_prefix in \
  "${CONDA_PREFIX:-}" \
  "${conda_base}" \
  "${HOME:-}/miniforge3" \
  "${HOME:-}/mambaforge" \
  "${HOME:-}/anaconda3" \
  "${HOME:-}/miniconda3" \
  /usr/local/apps/conda/25.3
do
  if [[ -z "${zstd_dir}" ]] && [[ -n "${zstd_prefix}" ]] &&
     [[ -f "${zstd_prefix}/lib/cmake/zstd/zstdConfig.cmake" ]]; then
    zstd_dir="${zstd_prefix}/lib/cmake/zstd"
  fi
done

echo "Building and installing FTK..."
"${script_dir}/build_ftk.sh"

ftk_install="${ftk_source}/install"
[[ -f "${ftk_install}/include/ftk/numeric/critical_point_type.hh" ]] ||
  die "FTK headers were not produced by the FTK build"
if [[ ! -f "${ftk_install}/lib64/liblibftk.so" ]] &&
   [[ ! -f "${ftk_install}/lib/liblibftk.so" ]]; then
  die "liblibftk.so was not produced by the FTK build"
fi

cmake_args=(
  -S "${repo_root}"
  -B "${build_dir}"
  "-DCMAKE_BUILD_TYPE=${build_type}"
  "-DCMAKE_CUDA_COMPILER=${cuda_compiler}"
  "-DCMAKE_CUDA_ARCHITECTURES=${cuda_architectures}"
  "-DCUCPSZ_NVCOMP_ROOT=${nvcomp_root}"
  "-DCUCPSZ_FTK_ROOT=${ftk_install}"
)

if [[ -n "${zstd_dir}" ]]; then
  cmake_args+=("-Dzstd_DIR=${zstd_dir}")
fi
if [[ -n "${zstd_root}" ]]; then
  cmake_args+=("-DCUCPSZ_ZSTD_ROOT=${zstd_root}")
fi

echo "Configuring cpSZ-GPU..."
cmake "${cmake_args[@]}"

echo "Building all cpSZ-GPU targets..."
cmake --build "${build_dir}" --parallel "${parallel}"

echo
echo "Build complete. Executables are in ${build_dir}/bin"
