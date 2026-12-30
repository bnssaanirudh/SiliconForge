CXX ?= c++
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
.PHONY: all test clean benchmark-smoke opt-sanitize opt-generic
all: build/siliconforge
build/siliconforge: src/main.cpp src/engine.cpp src/binary_model.cpp src/benchmark.cpp src/policy.cpp src/policy.hpp src/optimized.cpp src/optimized.hpp src/kernels.cpp src/kernels.hpp src/optimization.cpp src/engine.hpp src/benchmark.hpp src/binary_model.hpp Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) src/main.cpp src/engine.cpp src/binary_model.cpp src/benchmark.cpp src/policy.cpp src/optimized.cpp src/kernels.cpp src/optimization.cpp -pthread -lcrypto -o $@
	printf "%s\n" "$(CXX)" > build/compiler.txt
	printf "%s\n" "$(CXXFLAGS)" > build/flags.txt
	python3 -c 'import hashlib,pathlib; print(hashlib.sha256(pathlib.Path("build/siliconforge").read_bytes()).hexdigest())' > build/binary_sha256.txt
build/engine-api-test: tests/engine_api.cpp src/engine.cpp src/binary_model.cpp src/engine.hpp src/binary_model.hpp Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) tests/engine_api.cpp src/engine.cpp src/binary_model.cpp -lcrypto -o $@
build/optimized-api-test: tests/optimized_api.cpp tests/allocation_probe.cpp src/engine.cpp src/binary_model.cpp src/optimized.cpp src/kernels.cpp src/optimized.hpp src/kernels.hpp src/engine.hpp src/binary_model.hpp Makefile
	mkdir -p build
	$(CXX) $(CXXFLAGS) tests/optimized_api.cpp tests/allocation_probe.cpp src/engine.cpp src/binary_model.cpp src/optimized.cpp src/kernels.cpp -pthread -lcrypto -o $@
opt-sanitize:
	mkdir -p build
	$(CXX) -std=c++17 -O1 -g -ffp-contract=off -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie tests/optimized_api.cpp tests/allocation_probe.cpp src/engine.cpp src/binary_model.cpp src/optimized.cpp src/kernels.cpp -pthread -lcrypto -o build/optimized-sanitizer
	./build/optimized-sanitizer web/assets/har.sf
opt-generic:
	mkdir -p build
	$(CXX) $(CXXFLAGS) -DSF_DISABLE_SIMD tests/optimized_api.cpp tests/allocation_probe.cpp src/engine.cpp src/binary_model.cpp src/optimized.cpp src/kernels.cpp -pthread -lcrypto -o build/optimized-generic
	./build/optimized-generic web/assets/har.sf
test: all build/engine-api-test build/optimized-api-test
	./build/engine-api-test web/assets/har.sf
	./build/optimized-api-test web/assets/har.sf
	python3 -m unittest discover -s tests -v
benchmark-smoke: all
	python3 python/benchmark.py --model web/assets/har.sf --output runs/benchmark-smoke --synthetic-only --warmup 1 --iterations 2 --trials 2 --compiler "$(CXX)" --flags="$(CXXFLAGS)"
	python3 python/verify_benchmark.py runs/benchmark-smoke
clean:
	rm -rf build
