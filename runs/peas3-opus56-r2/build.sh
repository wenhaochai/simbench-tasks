#!/bin/sh
# builds the two libraries (new and old CPUs) from dem.c
cd "$(dirname "$0")"
gcc -O3 -march=x86-64-v3 -ffast-math -fno-math-errno -shared -fPIC dem.c -o dem_v3.so -lm
gcc -O3 -march=x86-64 -ffast-math -fno-math-errno -shared -fPIC dem.c -o dem_v1.so -lm
