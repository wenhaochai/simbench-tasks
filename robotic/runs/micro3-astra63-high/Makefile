CXXFLAGS = -O3 -std=c++17 -fPIC -Wall
all: dynamics.so draw.so
%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
