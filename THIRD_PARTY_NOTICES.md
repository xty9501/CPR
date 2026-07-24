# Third-Party Notices

## cuSZ / pSZ

cpSZ-GPU includes a source snapshot from the cuSZ project for its GPU Huffman
codec and supporting CUDA library.

- Upstream project: https://github.com/szcompressor/cuSZ
- Vendored revision: `d22d9c44b791da798ee8c4e8d68f3a1fb17613f1`
- Local source: `external/cusz`
- License: BSD 3-Clause; see `external/cusz/LICENSE`

The upstream copyright notices and redistribution conditions are retained in
the vendored license file. cuSZ/pSZ remains third-party software and is not
relicensed as part of cpSZ-GPU.

## NVIDIA nvCOMP

The optional ANS entropy codec is provided by NVIDIA nvCOMP. nvCOMP is an
external build and runtime dependency and is not vendored or relicensed by
cpSZ-GPU.

- Product page: https://developer.nvidia.com/nvcomp
- Package used for development: `nvidia-libnvcomp-cu12`
- Copyright: NVIDIA Corporation
- License: the license distributed with the NVIDIA nvCOMP package
