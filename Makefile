CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror
.PHONY: all test clean benchmark-smoke
all: build/siliconforge
build/siliconforge: src/main.cpp src/engine.cpp src/benchmark.cpp src/policy.cpp src/policy.hpp src/engine.hpp src/benchmark.hpp Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp src/engine.cpp src/benchmark.cpp src/policy.cpp -lcrypto -o $@
	printf "%s\n" "$(CXX)" > build/compiler.txt
	printf "%s\n" "$(CXXFLAGS)" > build/flags.txt
	python3 -c 'import hashlib,pathlib; print(hashlib.sha256(pathlib.Path("build/siliconforge").read_bytes()).hexdigest())' > build/binary_sha256.txt
build/engine-api-test: tests/engine_api.cpp src/engine.cpp src/engine.hpp Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) tests/engine_api.cpp src/engine.cpp -o $@
test: all build/engine-api-test
	./build/engine-api-test web/assets/har.sf
	python3 -m unittest discover -s tests -v
benchmark-smoke: all
	python3 python/benchmark.py --model web/assets/har.sf --output runs/benchmark-smoke --synthetic-only --warmup 1 --iterations 2 --trials 2 --compiler "$(CXX)" --flags="$(CXXFLAGS)"
	python3 python/verify_benchmark.py runs/benchmark-smoke
clean:
	rm -rf build
