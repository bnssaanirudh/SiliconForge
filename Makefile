CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror
.PHONY: all test clean
all: build/siliconforge
build/siliconforge: src/main.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $< -o $@
test: all
	python3 -m unittest discover -s tests -v
clean:
	rm -rf build
