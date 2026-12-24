gcc -O3 -march=x86-64-v2 -ffast-math -shared -fPIC dem.c -o dem.so -lm
gcc -O3 -march=x86-64-v2 -ffast-math -shared -fPIC raster.c -o raster.so -lm
