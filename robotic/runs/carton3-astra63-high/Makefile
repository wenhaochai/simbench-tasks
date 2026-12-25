CXXFLAGS = -O3 -fPIC -std=c++17 -ffast-math -fno-math-errno
all: dynamics.so raster.so

%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared -o $@ $<
