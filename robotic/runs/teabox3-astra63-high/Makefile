# Shared libraries are built ahead of time so the simulator also runs read-only.
CXXFLAGS = -Ofast -std=c++17 -shared -fPIC
all: dynamics.so draw.so

%.so: %.cpp math3.h
	$(CXX) $(CXXFLAGS) $< -o $@
