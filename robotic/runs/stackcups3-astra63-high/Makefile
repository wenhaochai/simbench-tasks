CXXFLAGS = -std=c++17 -Wall -O3 -ffast-math -fPIC

all: contact.so render.so

%.so: %.cpp vector.h
	$(CXX) $(CXXFLAGS) -shared $< -o $@
