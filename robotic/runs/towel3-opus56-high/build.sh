#!/bin/sh
# builds the engine and the rasterizer: AVX2 version and a plain x86-64 version (chosen at run time)
cd "$(dirname "$0")"
cc -O3 -march=x86-64-v3 -ffast-math -fno-finite-math-only -shared -fPIC -o cloth.so cloth.c raster.c -lm
cc -O3 -ffast-math -fno-finite-math-only -shared -fPIC -o cloth_base.so cloth.c raster.c -lm
