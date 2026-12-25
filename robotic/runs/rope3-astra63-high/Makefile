# The simulator loads the supplied shared libraries directly. This target
# reproduces them from source on the development environment.
CXXFLAGS = -std=c++17 -O3 -fPIC -ffast-math
all: physics.so raster.so
physics.so: physics.cpp
	$(CXX) $(CXXFLAGS) -march=x86-64-v3 -shared $< -o $@
raster.so: raster.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
