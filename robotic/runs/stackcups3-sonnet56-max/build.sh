#!/bin/sh
# Rebuilds engine.so (physics engine and rasteriser) from engine.c.
cd "$(dirname "$0")" && gcc -O3 -ffast-math -fPIC -c engine.c -o engine.o && gcc -shared engine.o -o engine.so -lm && rm engine.o
