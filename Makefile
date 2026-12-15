UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

# -ffp-contract=off: simd.cc relies on the scalar kernel rounding exactly like
# the vector kernels, so the compiler must not fuse multiply-adds on its own.
CXXFLAGS += -O3 -Wall -std=c++17 -fPIC -ffp-contract=off

# SIMD backend (see simd.cc). AVX2+FMA must be enabled explicitly on x86_64;
# NEON is part of the baseline arm64/aarch64 ISA and needs no flags.
ifeq ($(UNAME_M),x86_64)
CXXFLAGS += -mavx2 -mfma
endif

# `make NO_SIMD=1` builds the scalar fallback, e.g. to compare against it.
ifeq ($(NO_SIMD),1)
CPPFLAGS += -DLOWESSLIB_NO_SIMD
endif

ifeq ($(UNAME_S),Darwin)
# Apple clang ships without an OpenMP runtime. Prefer the libomp of the active
# Python environment (e.g. conda's llvm-openmp), so the extension shares one
# runtime with numpy & co, then Homebrew's. Override with `make OMP_PREFIX=...`.
ifndef OMP_PREFIX
OMP_CANDIDATES := $(shell python3 -c 'import sys; print(sys.prefix)') \
                  $(shell brew --prefix libomp 2>/dev/null)
OMP_PREFIX := $(firstword $(foreach p,$(OMP_CANDIDATES),$(if $(wildcard $(p)/include/omp.h),$(p))))
endif
ifneq ($(OMP_PREFIX),)
OMP_CFLAGS  = -Xpreprocessor -fopenmp -I$(OMP_PREFIX)/include
# Link libomp by path: `-L$(OMP_PREFIX)/lib` would also capture whatever
# else lives there, e.g. conda's own libc++.
OMP_LDFLAGS = $(OMP_PREFIX)/lib/libomp.dylib -Wl,-rpath,$(OMP_PREFIX)/lib
else
$(warning libomp not found, building without OpenMP: `conda install llvm-openmp` or `brew install libomp`)
endif
# Python symbols are resolved by the interpreter at import time
LDFLAGS += -undefined dynamic_lookup
else
OMP_CFLAGS  = -fopenmp
OMP_LDFLAGS = -fopenmp
endif

CPPFLAGS += $(shell python3 -m pybind11 --includes)
CPPFLAGS += $(shell python3-config --includes)
CPPFLAGS += -DNDEBUG

# Sources and objects
SRCS = lowess.cc lowesslib.cc expectile.cc forecast.cc simd.cc
OBJS = $(SRCS:.cc=.o)
HDRS = $(wildcard inc/*.h)

lowesslib.so: $(OBJS)
	$(CXX) $(CXXFLAGS) -shared -o $@ $(OBJS) $(OMP_LDFLAGS) $(LDFLAGS)

%.o: %.cc $(HDRS)
	$(CXX) $(CXXFLAGS) $(OMP_CFLAGS) $(CPPFLAGS) -c $< -o $@

test: lowesslib.so
	python -m pytest tests/ -v

format:
	astyle -A4 -S -z2 -n -j *.cc inc/*.h

clean:
	rm -rf build dist lowesslib.egg-info lowesslib.so $(OBJS)

.PHONY: test format clean
