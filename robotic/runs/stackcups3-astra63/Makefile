# Optional: rebuild the two single-threaded libraries (not run by sim.py).
CXX ?= g++
CXXFLAGS = -std=c++17 -O3 -fPIC -fno-math-errno -ffp-contract=off -Wall -Wextra

all: dynamics.so raster.so

%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
