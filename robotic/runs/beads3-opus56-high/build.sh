#!/bin/sh
cd "$(dirname "$0")" && gcc -O3 -march=x86-64-v2 -ffast-math -shared -fPIC -Wall -Wno-misleading-indentation -o new.so dem.c rast.c -lm && mv new.so dem.so
