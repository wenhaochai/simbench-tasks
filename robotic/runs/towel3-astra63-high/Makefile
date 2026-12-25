CXXFLAGS = -Wall -std=c++17 -O3 -ffast-math -fPIC

all: physics.so raster.so

%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
