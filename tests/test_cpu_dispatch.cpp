// Include the implementation so the private quantized kernels can be tested.
#include "../engine/plamo3_nano.cpp"

#include <cassert>
#include <random>

int main(int argc, char** argv) {
    const char* selected = plamo3_cpu_kernel();
    printf("Active Q4 kernel: %s\n", selected);
    if (argc > 1 && strcmp(argv[1], selected) != 0) {
        fprintf(stderr, "Expected %s, got %s\n", argv[1], selected);
        return 1;
    }

    constexpr int cols = 1536;
    constexpr int blocks = cols / 32;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> weight(0, 255);
    std::uniform_int_distribution<int> activation(-127, 127);
    for (int trial = 0; trial < 64; ++trial) {
        ActQ8 act;
        act.q.resize(cols);
        act.s32.resize(blocks);
        std::vector<uint8_t> row(blocks * 18);
        float expected = 0.0f;
        for (int b = 0; b < blocks; ++b) {
            uint8_t* blk = row.data() + b * 18;
            const uint16_t scale = 0x3c00; // IEEE half = 1.0
            memcpy(blk, &scale, sizeof(scale));
            act.s32[b] = 0.125f;
            for (int j = 0; j < 32; ++j) act.q[b * 32 + j] = (int8_t)activation(rng);
            int32_t sum = 0;
            for (int j = 0; j < 16; ++j) {
                blk[2+j] = (uint8_t)weight(rng);
                sum += ((blk[2+j] & 15) - 8) * act.q[b*32+j];
                sum += ((blk[2+j] >> 4) - 8) * act.q[b*32+j+16];
            }
            expected += act.s32[b] * sum;
        }
        const float got = dot_q4_0_q8(row.data(), act, cols);
        if (got != expected) {
            fprintf(stderr, "Mismatch: %f vs %f\n", got, expected);
            return 2;
        }
#if defined(__aarch64__) && defined(__ARM_NEON)
        if (dot_q4_0_q8_neon(row.data(),act,cols) != expected) return 3;
#endif
#if defined(PLAMO3_RUNTIME_DOTPROD)
        if (cpu_has_dotprod() && dot_q4_0_q8_sdot(row.data(),act,cols) != expected) return 4;
#endif
    }
    puts("All Q4 dot product comparisons passed.");
    return 0;
}
