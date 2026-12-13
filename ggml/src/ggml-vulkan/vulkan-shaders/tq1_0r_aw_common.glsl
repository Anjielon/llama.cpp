#ifndef TQ1_0R_AW_COMMON_GLSL
#define TQ1_0R_AW_COMMON_GLSL

// AWSRC records of TQ1_0R_AW. CPU reference: ggml-quants.c (ggml_aw_mix, ggml_aw_basis, ggml_tq1_0r_aw_tile).
// Blocks are read as 32-bit words: 280 bytes = 70 words per block, record g at byte 224 + 7 g.

const uint TQ1AW_WORDS = 70u;

uint aw_mix(uint x) {
    x ^= x >> 16; x *= 0x7feb352du;
    x ^= x >> 15; x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// byte o of the block whose first word is wb
uint aw_byte(const uint wb, const uint o) {
    return (data_aw[wb + (o >> 2)] >> (8u * (o & 3u))) & 255u;
}

// Decoded record: seed, coefficients q0, q1, factor f = 2^e / sqrt(128) (0 if inactive), and the basis
// parameters (multiplier a, offset b, columns c0, c1) of the seeded signed, permuted Hadamard matrix.
struct aw_rec {
    uint seed;
    float q0;
    float q1;
    float f;
    uint a;
    uint b;
    uint c0;
    uint c1;
};

aw_rec aw_read(const uint wb, const uint g) {
    const uint o = 224u + 7u * g;
    aw_rec r;
    r.seed = aw_byte(wb, o) | (aw_byte(wb, o + 1u) << 8) | (aw_byte(wb, o + 2u) << 16) | (aw_byte(wb, o + 3u) << 24);
    const uint qq = aw_byte(wb, o + 4u);
    r.q0 = float(int((qq & 15u) ^ 8u) - 8);
    r.q1 = float(int((qq >> 4) ^ 8u) - 8);
    const int e = int(aw_byte(wb, o + 5u) ^ 128u) - 128;
    r.f = ((aw_byte(wb, o + 6u) & 1u) != 0u) ? ldexp(1.0, e) * 0.08838834764831845 : 0.0;
    r.a  = (aw_mix(r.seed ^ 0x9E3779B9u) & 127u) | 1u;
    r.b  =  aw_mix(r.seed ^ 0x85EBCA6Bu) & 127u;
    r.c0 =  aw_mix(r.seed ^ 0xC2B2AE35u) & 127u;
    r.c1 =  aw_mix(r.seed ^ 0x27D4EB2Fu) & 127u;
    if (r.c1 == r.c0) {
        r.c1 ^= 1u;
    }
    return r;
}

// sign word w (0..3) of the record: bit c & 31 of word c >> 5 set = -1
uint aw_sign_word(const aw_rec r, const uint w) {
    return aw_mix(r.seed + 0x165667B1u * (w + 1u));
}

// integer value q0 * b0[c] + q1 * b1[c] (without the 1/sqrt(128)) of tile element c, given its sign word
float aw_value(const aw_rec r, const uint sw, const uint c) {
    const uint i = (r.a * c + r.b) & 127u;
    const float h0 = ((bitCount(i & r.c0) & 1) != 0) ? -1.0 : 1.0;
    const float h1 = ((bitCount(i & r.c1) & 1) != 0) ? -1.0 : 1.0;
    const float s = (((sw >> (c & 31u)) & 1u) != 0u) ? -1.0 : 1.0;
    return s * (r.q0 * h0 + r.q1 * h1);
}

#endif // TQ1_0R_AW_COMMON_GLSL
