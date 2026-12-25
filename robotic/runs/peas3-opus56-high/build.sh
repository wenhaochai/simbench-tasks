#!/bin/sh
# builds the two C libraries: AVX2 version and a version for any x86-64 machine
cd "$(dirname "$0")"
for a in "x86-64-v3:" "x86-64:_base"; do
  gcc -O3 -march=${a%%:*} -ffast-math -funroll-loops -shared -fPIC -o libpeas${a#*:}.so src/dem.c -lm
  gcc -O3 -march=${a%%:*} -ffast-math -funroll-loops -shared -fPIC -o librender${a#*:}.so src/render.c -lm
done
