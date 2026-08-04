# FaCTz: Fast Critical-Point and Topology-Aware GPU Compression for Scientific Vector Fields

Critical-point-preserving compression for vector fields, with CPU and CUDA
implementations.

## Repository Layout

```text
apps/                 Command-line entry points
cmake/                Project-specific CMake dependency discovery
include/              Public CPU headers
src/                  CPU library implementation
src/cuda/             Reusable CUDA codecs, kernels, and format definitions
tests/                 CPU tests and the online CPU/GPU reference test
experiments/           Historical CUDA implementations (not built by default)
external/              Vendored third-party sources and compatibility headers
scripts/               Build helpers
data/                  Input data and local codec output
artifacts/             Local benchmark and profiler output
```

All executables are generated under `build/bin/`; source directories remain
free of object files and binaries.

## Dependencies

The default build requires:

- CMake 3.21 or newer and a C++17 compiler
- CUDA Toolkit(cuda/12.6)
- Zstandard development package (headers and library)
- FTK, installed under `external/ftk/install` or specified with
  `CUCPSZ_FTK_ROOT`
- nvCOMP 5.x, discoverable through `CUCPSZ_NVCOMP_ROOT` or `NVCOMP_ROOT`

The compatible cuSZ/pSZ source is vendored in `external/cusz` and is built
automatically inside the main CMake build tree. A separate cuSZ installation is
not required.

One way to install nvCOMP 5.x for CUDA 12 is:

```bash
python3 -m pip install --target "$HOME/.local/nvcomp-cu12" \
  nvidia-libnvcomp-cu12
```

The default nvCOMP search also checks
`$HOME/.local/nvcomp-cu12/nvidia/libnvcomp`.

Install the Zstandard development package with the package manager for your
system, for example:

```bash
sudo apt-get install libzstd-dev       # Ubuntu/Debian
sudo dnf install libzstd-devel         # Fedora/RHEL
conda install -c conda-forge zstd      # Conda
```

## Build

For a one-command setup, the bootstrap script initializes or clones FTK under
`external/ftk`, builds and installs it, configures cpSZ-GPU, and builds every
default target:

```bash
./scripts/bootstrap_and_build.sh
```

It checks `CUDACXX`, `CUCPSZ_NVCOMP_ROOT`, `CUCPSZ_ZSTD_ROOT`, and
`CUCPSZ_ZSTD_DIR` when the corresponding dependency is not available in a
default location. An active Conda environment is also checked for Zstandard.
The bootstrap script also checks the base installation reported by `conda info
--base` and common user-level Conda locations. For example:

```bash
CUDACXX=/path/to/cuda/bin/nvcc \
CUCPSZ_NVCOMP_ROOT=/path/to/libnvcomp \
CUCPSZ_ZSTD_ROOT=/path/to/zstd \
./scripts/bootstrap_and_build.sh
```

`CUCPSZ_ZSTD_ROOT` should name an installation prefix containing `include/`
and `lib/` or `lib64/`. If the installation provides `zstdConfig.cmake`, set
`CUCPSZ_ZSTD_DIR` to its directory instead. CMake also accepts `ZSTD_ROOT` and
`zstd_DIR` directly.

Configure from the repository root. On systems where `nvcc` is not on `PATH`,
set it explicitly:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc \
  -DCUCPSZ_NVCOMP_ROOT="$HOME/.local/nvcomp-cu12/nvidia/libnvcomp" \
  -DCUCPSZ_FTK_ROOT="$PWD/external/ftk/install"

cmake --build build --parallel 8
```

The default CUDA architectures are 70, 75, 80, and 86. Override them at
configure time when appropriate:

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES="80;86"
```

To build only the six maintained tools:

```bash
cmake --build build --parallel 8 --target \
  cpszg_2d cpszg_2d_online \
  decpszg_2d decpszg_2d_online \
  verify_cpszg_2d test_online_cp_reference
```

The same workflow is available through `scripts/build.sh`. The old
`src/Makefile` remains as a compatibility wrapper, but it delegates to the
root CMake build and no longer writes executables into `src/`.

If FTK source is present but not installed, run `scripts/build_ftk.sh` first.
The legacy CPU library can be disabled with
`-DCUCPSZ_BUILD_CPU_LIBRARY=OFF`; GPU tools can be disabled with
`-DCUCPSZ_BUILD_GPU=OFF`.

## Compress, Decompress, and Verify

```bash
./build/bin/cpszg_2d data/uf.dat data/vf.dat 2400 3600 0.1 ans
./build/bin/decpszg_2d \
  data/uf.dat.cucpsz \
  data/uf.dat.cucpsz.out \
  data/vf.dat.cucpsz.out \
  ans
./build/bin/verify_cpszg_2d \
  data/uf.dat data/vf.dat \
  data/uf.dat.cucpsz.out data/vf.dat.cucpsz.out \
  2400 3600
```

`cpszg_2d` writes a combined U/V `.cucpsz` container. `decpszg_2d` reads
that container and writes the two requested output fields.
`verify_cpszg_2d` compares critical-point simplex IDs and types and returns a
nonzero status on a mismatch.

The codec argument is `hf` for the GPU Huffman path or `ans` for nvCOMP ANS.
It defaults to `hf` when omitted. The selected codec is stored in the container
header, and the decompressor rejects a mismatched argument.

## Online GPU Path

The online path derives a per-point error bound while traversing a hierarchical
checkerboard. It uses a separate `CUCPONL` container:

```bash
./build/bin/cpszg_2d_online \
  data/uf.dat data/vf.dat 2400 3600 0.1 ans 16
./build/bin/decpszg_2d_online \
  data/uf.dat.online.cucpsz \
  data/uf.dat.online.out \
  data/vf.dat.online.out \
  ans
```

The entropy codec defaults to `ans`, and the anchor stride defaults to `16`.
Supported anchor strides are `16`, `32`, and `64`.

For small regression fields, `test_online_cp_reference` runs the same hierarchy
on the CPU and checks bit identity against the GPU-produced output:

```bash
./build/bin/test_online_cp_reference \
  data/uf.dat data/vf.dat \
  data/uf.dat.online.out data/vf.dat.online.out \
  2400 3600 0.1 16
```

## Third-Party Software

The vendored cuSZ/pSZ source retains its upstream copyright and license. The
nvCOMP package is supplied separately by NVIDIA. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and
[`external/cusz/LICENSE`](external/cusz/LICENSE).
