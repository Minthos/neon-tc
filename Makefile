CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -Wall -Wextra -Wno-unused-parameter -Wno-missing-field-initializers -pthread
LDFLAGS := -lvulkan -lshaderc -pthread

TARGET := jtc_bench
SCENE_TARGET := scene_bench
SRCS := src/main.cpp
HDRS := src/pbr_gen.hpp src/bcn_ref.hpp src/jtc_cpu.hpp src/shaders.hpp src/vk_bench.hpp
SCENE_HDRS := $(HDRS) src/jtc8_codec.hpp src/gltf_scene.hpp src/scene_shaders.hpp src/gpu_jtc8_enc.hpp src/bc7_fast.hpp src/jtc_direct.hpp src/gpu_jtc_direct_enc.hpp src/nntc_scene_helper.hpp

all: $(TARGET) $(SCENE_TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) $(SRCS) -o $(TARGET) $(LDFLAGS)

$(SCENE_TARGET): src/scene_bench.cpp $(SCENE_HDRS)
	$(CXX) $(CXXFLAGS) src/scene_bench.cpp -o $(SCENE_TARGET) $(LDFLAGS)

clean:
	rm -f $(TARGET) $(SCENE_TARGET)

.PHONY: all clean
