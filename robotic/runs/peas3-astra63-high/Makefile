CXXFLAGS := -std=c++17 -O3 -march=x86-64-v3 -ffast-math -Wall -fPIC
all: grain.so raster.so
%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
