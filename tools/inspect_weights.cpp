// inspect_weights — print every tensor in a .safetensors file.
// Usage: ./inspect_weights models/gpt2/model.safetensors
#include <cstdio>
#include <exception>
#include "../src/loader/safetensors.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <file.safetensors>\n", argv[0]);
        return 2;
    }
    try {
        engine::SafeTensors st(argv[1]);
        std::printf("%s", st.summary().c_str());
        for (const auto& [k, v] : st.metadata()) std::printf("metadata: %s = %s\n", k.c_str(), v.c_str());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}