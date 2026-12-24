cd "$(dirname "$0")"
gcc -O3 -ffast-math -march=x86-64-v3 -shared -fPIC engine.c -o tmp.so -lm && mv tmp.so engine_avx2.so
gcc -O3 -ffast-math -shared -fPIC engine.c -o tmp.so -lm && mv tmp.so engine.so
