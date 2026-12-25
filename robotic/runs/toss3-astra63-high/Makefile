CXXFLAGS := -O3 -std=c++17 -Wall -fPIC
all: physics.so draw.so

%.so: %.cpp
	$(CXX) $(CXXFLAGS) -shared $< -o $@
