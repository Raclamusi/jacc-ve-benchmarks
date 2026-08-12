CXX = nc++
CXXFLAGS = \
	-std=gnu++17 \
	-Wall \
	-O4 \
	-finline-functions \
	-msched-none \
	-fopenmp \
	#-ftrace

all: nbody

.PHONY: all clean

clean:
	$(RM) -f nbody.s
	$(RM) -f nbody

nbody.s: nbody.cpp Makefile
	$(CXX) -S $< $(CXXFLAGS) -report-all -o $@

nbody: nbody.s
	$(CXX) $< $(CXXFLAGS) -o $@
