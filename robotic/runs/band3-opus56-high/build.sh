#!/bin/sh
# builds the engine: libband.so needs AVX2, libband_generic.so runs on any x86-64
cd "$(dirname "$0")"
F="-O3 -ffast-math -fno-finite-math-only -fPIC -shared -Wno-psabi"
gcc $F -march=x86-64-v3 -o libband.so band.c raster.c -lm && gcc $F -march=x86-64 -o libband_generic.so band.c raster.c -lm
