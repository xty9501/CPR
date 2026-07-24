# Compatibility wrapper for the former src-local build.
# New development should invoke CMake from the repository root.

CMAKE ?= cmake
BUILD_DIR ?= ../build
CMAKE_BUILD_PARALLEL_LEVEL ?= 8
CMAKE_ARGS ?= -DCMAKE_BUILD_TYPE=Release

ifneq ($(NVCC),)
CMAKE_ARGS += -DCMAKE_CUDA_COMPILER=$(NVCC)
endif
ifneq ($(NVCOMP_ROOT),)
CMAKE_ARGS += -DCUCPSZ_NVCOMP_ROOT=$(NVCOMP_ROOT)
endif
ifneq ($(CUSZ_CUDA_ARCHS),)
CMAKE_ARGS += -DCMAKE_CUDA_ARCHITECTURES="$(CUSZ_CUDA_ARCHS)"
endif

.PHONY: all configure cpsz decpsz cpsz_online decpsz_online verify \
	online_reference_test clean

all: configure
	$(CMAKE) --build $(BUILD_DIR) --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)

configure:
	$(CMAKE) -S .. -B $(BUILD_DIR) $(CMAKE_ARGS)

cpsz: configure
	$(CMAKE) --build $(BUILD_DIR) --target cpszg_2d --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)

decpsz: configure
	$(CMAKE) --build $(BUILD_DIR) --target decpszg_2d --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)

cpsz_online: configure
	$(CMAKE) --build $(BUILD_DIR) --target cpszg_2d_online --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)

decpsz_online: configure
	$(CMAKE) --build $(BUILD_DIR) --target decpszg_2d_online --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)

verify: configure
	$(CMAKE) --build $(BUILD_DIR) --target verify_cpszg_2d --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)

online_reference_test: configure
	$(CMAKE) --build $(BUILD_DIR) --target test_online_cp_reference --parallel $(CMAKE_BUILD_PARALLEL_LEVEL)

clean:
	$(CMAKE) --build $(BUILD_DIR) --target clean
