// [k][row]
shared float16_t buf_a[BK * BM];

#if defined(DATA_A_MXFP4)
// pairs of 4-bit codes to f16. The bits of a code are the low bits of the f16 exponent and the first bit of its mantissa, that gives 2^-14 times the value
f16vec2 decode(const uint x) {
    return unpackFloat2x16(((x & 0x00070007u) << 9) | ((x & 0x00080008u) << 12)) * float16_t(16384.0);
}
#endif

void store_a(const uint k, const uint row, const f16vec2 v) {
    buf_a[(k    ) * BM + row] = v.x;
    buf_a[(k + 1) * BM + row] = v.y;
}

// Every lane has one row. It reads whole cache lines and keeps them in registers, the lines would be lost from the cache until the next block
uint raw[17];

void load_a(const uint pos_a, const uint k, const bool row_ok) {
    if (gl_LocalInvocationIndex >= BM) {
        return; // the waves after the first four only use the rows
    }
    if (k % CHUNK_K == 0) {
        if (row_ok) {
            raw = data_a[pos_a + k / CHUNK_K].v;
        } else {
            [[unroll]] for (uint i = 0; i < 17; i++) {
                raw[i] = 0;
            }
        }
    } else {
#if defined(DATA_A_MXFP4)
        [[unroll]] for (uint i = 0; i < 12; i++) {
            raw[i] = (raw[i + 4] >> 8) | (raw[i + 5] << 24);
        }
        raw[12] = raw[16] >> 8;
#else
        [[unroll]] for (uint i = 0; i < 8; i++) {
            raw[i] = (raw[i + 8] >> 16) | (raw[i + 9] << 16);
        }
        raw[8] = raw[16] >> 16;
#endif
    }

    const uint row = gl_LocalInvocationIndex;
#if defined(DATA_A_MXFP4)
    const float16_t d = float16_t(uintBitsToFloat((raw[0] & 0xffu) << 23));
    [[unroll]] for (uint i = 0; i < 4; i++) {
        const uint q = (raw[i] >> 8) | (raw[i + 1] << 24);
        // the low halves of the bytes are k = 0 to 15, the high halves k = 16 to 31
        store_a(4 * i,      row, decode((q & 0xfu) | ((q << 8) & 0xf0000u)) * d);
        store_a(4 * i + 2,  row, decode(((q >> 16) & 0xfu) | ((q >> 8) & 0xf0000u)) * d);
        store_a(4 * i + 16, row, decode(((q >> 4) & 0xfu) | ((q << 4) & 0xf0000u)) * d);
        store_a(4 * i + 18, row, decode(((q >> 20) & 0xfu) | ((q >> 12) & 0xf0000u)) * d);
    }
#else
    const float16_t d = unpackFloat2x16(raw[0]).x;
    [[unroll]] for (uint i = 0; i < 8; i++) {
        const i8vec4 q = unpack8(int((raw[i] >> 16) | (raw[i + 1] << 16)));
        store_a(4 * i,     row, f16vec2(q.xy) * d);
        store_a(4 * i + 2, row, f16vec2(q.zw) * d);
    }
#endif
}

// One block of a times 16 columns of b. The lanes c*4 to c*4 + 3 hold the 32 values of column c, 8 each
void mul_add_block(const f16vec2 b[4], inout f16vec4 sums[COLS]) {
    [[unroll]] for (uint i = 0; i < BK / 2; i++) {
        const uint ia = 2 * i * BM + gl_SubgroupInvocationID * ROWS;
        const f16vec4 a0 = f16vec4(buf_a[ia],      buf_a[ia      + 1], buf_a[ia      + 2], buf_a[ia      + 3]);
        const f16vec4 a1 = f16vec4(buf_a[ia + BM], buf_a[ia + BM + 1], buf_a[ia + BM + 2], buf_a[ia + BM + 3]);
        [[unroll]] for (uint c = 0; c < COLS; c++) {
            // a scalar register, all lanes use the same column
            const f16vec2 s = unpackFloat2x16(subgroupBroadcast(packFloat2x16(b[i % 4]), c * 4 + i / 4));
            sums[c] = fma(a0, s.xxxx, sums[c]);
            sums[c] = fma(a1, s.yyyy, sums[c]);
        }
    }
}
