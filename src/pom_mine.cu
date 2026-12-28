// Keryx Proof-of-Model mining kernel (design A), loaded into candle's CUDA context.
// Per nonce: seed-fold + data-dependent gather walk over the resident weight blob +
// pow-fold + target check. Only mix64 + memory reads (light → high hashrate). Mirrors
// pom-q4-probe::pom_mine. The seed/pow folds MUST match the host (src/pom.rs build_proof).

#include <cstdint>

__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27; x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

__device__ __forceinline__ unsigned long long pom_seed_fold(
    unsigned long long nonce, unsigned long long time_,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3) {
    unsigned long long s = mix64(nonce ^ 0x4B65727978531ULL);
    s = mix64(s ^ time_);
    s = mix64(s ^ p0); s = mix64(s ^ p1); s = mix64(s ^ p2); s = mix64(s ^ p3);
    return s;
}

// ── H10 one-way seed = leading 64 bits of PowHash (cSHAKE256 "ProofOfWorkHash"). ──
// Keccak-f[1600] permutation, byte-identical to the host keccak::f1600 and to
// miner-upstream v0.5.3's cuda/keccak_f1600.cuh. Verified vs the node's pinned golden vectors.
__device__ __forceinline__ unsigned long long keccak_rotl64(unsigned long long x, unsigned int n) {
    return (x << n) | (x >> (64u - n));
}
__device__ __forceinline__ void keccak_f1600(unsigned long long st[25]) {
    const unsigned long long RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL};
    const unsigned int RHO[24] = {1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44};
    const unsigned int PI[24] = {10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1};
    unsigned long long bc[5];
    #pragma unroll
    for (int round = 0; round < 24; round++) {
        #pragma unroll
        for (int i = 0; i < 5; i++) bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        #pragma unroll
        for (int i = 0; i < 5; i++) {
            const unsigned long long t = bc[(i + 4) % 5] ^ keccak_rotl64(bc[(i + 1) % 5], 1);
            #pragma unroll
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        unsigned long long t = st[1];
        #pragma unroll
        for (int i = 0; i < 24; i++) {
            const unsigned int j = PI[i];
            const unsigned long long tmp = st[j];
            st[j] = keccak_rotl64(t, RHO[i]);
            t = tmp;
        }
        #pragma unroll
        for (int j = 0; j < 25; j += 5) {
            #pragma unroll
            for (int i = 0; i < 5; i++) bc[i] = st[j + i];
            #pragma unroll
            for (int i = 0; i < 5; i++) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        st[0] ^= RC[round];
    }
}

// Initial sponge state of cSHAKE256("ProofOfWorkHash") — MUST equal src/pom.rs POW_HASH_INITIAL_STATE.
__device__ __constant__ unsigned long long POW_HASH_INITIAL_STATE[25] = {
    1242148031264380989ULL, 3008272977830772284ULL, 2188519011337848018ULL, 1992179434288343456ULL, 8876506674959887717ULL,
    5399642050693751366ULL, 1745875063082670864ULL, 8605242046444978844ULL, 17936695144567157056ULL, 3343109343542796272ULL,
    1123092876221303306ULL, 4963925045340115282ULL, 17037383077651887893ULL, 16629644495023626889ULL, 12833675776649114147ULL,
    3784524041015224902ULL, 1082795874807940378ULL, 13952716920571277634ULL, 13411128033953605860ULL, 15060696040649351053ULL,
    9928834659948351306ULL, 5237849264682708699ULL, 12825353012139217522ULL, 6706187291358897596ULL, 196324915476054915ULL};

// H10 seed for one nonce. r0..r3 = RAW pre_pow_hash LE u64 words (NOT v4-salted). Absorbs
// pph→[0..3], timestamp→[4], nonce→[9] into the pre-padded sponge, one f1600, returns lane 0.
__device__ __forceinline__ unsigned long long pom_seed_fold_h10(
    unsigned long long nonce, unsigned long long time_,
    unsigned long long r0, unsigned long long r1, unsigned long long r2, unsigned long long r3) {
    unsigned long long st[25];
    #pragma unroll
    for (int i = 0; i < 25; i++) st[i] = POW_HASH_INITIAL_STATE[i];
    st[0] ^= r0; st[1] ^= r1; st[2] ^= r2; st[3] ^= r3;
    st[4] ^= time_;
    st[9] ^= nonce;
    keccak_f1600(st);
    return st[0];
}

// H10 seed pre-pass: one CUDA thread per nonce, so every lane in a warp computes useful work.
// Keeping the 25-lane Keccak state out of the walk kernels is important: inlining it there added
// 24-40 registers plus a 192-byte stack frame to EVERY walk lane even though only lane 0 executed
// it, cutting the occupancy available to hide the 256 dependent model reads.  The resulting 8-byte
// seed/nonce array is tiny next to the 256 KiB of model traffic each nonce consumes.
extern "C" __global__ void pom_seed_h10_batch(
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long time_, unsigned long long nonce_base, unsigned long long n_nonces,
    unsigned long long* seeds) {
    const unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i < n_nonces) {
        seeds[i] = pom_seed_fold_h10(nonce_base + i, time_, p0, p1, p2, p3);
    }
}

// Select a precomputed H10 seed, or retain the cheap reversible pre-H10 fold. The walk kernels do
// not reference pom_seed_fold_h10 directly, allowing ptxas to keep Keccak's state and stack entirely
// out of their resource footprint.
__device__ __forceinline__ unsigned long long pom_seed_fold_era(
    unsigned int h10, const unsigned long long* h10_seeds, unsigned long long seed_index,
    unsigned long long nonce, unsigned long long time_,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3) {
    return h10 ? h10_seeds[seed_index] : pom_seed_fold(nonce, time_, p0, p1, p2, p3);
}

__device__ __forceinline__ void pom_pow_fold(
    unsigned long long fin, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long out[4]) {
    out[0] = mix64(fin ^ p0 ^ 0x9E3779B97F4A7C15ULL);
    out[1] = mix64(out[0] ^ p1 ^ 0xC2B2AE3D27D4EB4FULL);
    out[2] = mix64(out[1] ^ p2 ^ 0x165667B19E3779F9ULL);
    out[3] = mix64(out[2] ^ p3 ^ 0xD6E8FEB86659FD93ULL);
}

__device__ __forceinline__ bool pom_le_leq(const unsigned long long a[4],
                                           unsigned long long b0, unsigned long long b1,
                                           unsigned long long b2, unsigned long long b3) {
    if (a[3] != b3) return a[3] < b3;
    if (a[2] != b2) return a[2] < b2;
    if (a[1] != b1) return a[1] < b1;
    return a[0] <= b0;
}
// ============================ PoM v3 (H6 matrix-state walk) ============================
// Byte-exact mirror of the node's consensus/core/src/pom_v3.rs / POM_V3_SPEC.md.
// One CUDA block = one nonce; blockDim.x == 256 == D; thread x owns state row x as 64
// packed uint32 registers. The 64 KB tile lives in dynamic shared memory (requires the
// opt-in shared attribute; cc >= 7.0).

#define V3_D 256
#define V3_D4 (V3_D / 4)
#define V3_K_MAX 256
#define V3_TILE_BYTES 65536
#define V3_TILE_CHUNKS 2048

#define V3_S0_ROW_SALT 0x6B61F28F3CC48744ULL
#define V3_OFFSET_FIRST_SALT 0x3F1F886D659E316AULL
#define V3_OFFSET_STEP_SALT 0xD4C194F3ADB3B1C7ULL

// --- blake3 (single-chunk path: inputs <= 1024 B, counter 0) ---

__device__ static const unsigned int B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
};

__device__ static const unsigned char B3_SCHED[7][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8},
    {3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1},
    {10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6},
    {12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4},
    {9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7},
    {11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13},
};

#define B3_CHUNK_START 1u
#define B3_CHUNK_END 2u
#define B3_ROOT 8u

__device__ __forceinline__ unsigned int b3_rotr(unsigned int x, int n) {
    return __funnelshift_r(x, x, n);
}

__device__ __forceinline__ void b3_g(unsigned int* v, int a, int b, int c, int d,
                                     unsigned int mx, unsigned int my) {
    v[a] += v[b] + mx; v[d] = b3_rotr(v[d] ^ v[a], 16);
    v[c] += v[d];      v[b] = b3_rotr(v[b] ^ v[c], 12);
    v[a] += v[b] + my; v[d] = b3_rotr(v[d] ^ v[a], 8);
    v[c] += v[d];      v[b] = b3_rotr(v[b] ^ v[c], 7);
}

__device__ __forceinline__ void b3_compress(unsigned int cv[8], const unsigned int m[16],
                                            unsigned int block_len, unsigned int flags) {
    unsigned int v[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) v[i] = cv[i];
    v[8] = B3_IV[0]; v[9] = B3_IV[1]; v[10] = B3_IV[2]; v[11] = B3_IV[3];
    v[12] = 0; v[13] = 0; v[14] = block_len; v[15] = flags;
    #pragma unroll
    for (int r = 0; r < 7; r++) {
        const unsigned char* s = B3_SCHED[r];
        b3_g(v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
        b3_g(v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
        b3_g(v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
        b3_g(v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
        b3_g(v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
        b3_g(v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
        b3_g(v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
        b3_g(v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = v[i] ^ v[i + 8];
}

// blake3 of one 256 B state row (64 packed words): 4 blocks of one chunk.
__device__ __forceinline__ void b3_hash_row(const unsigned int row[64], unsigned int out[8]) {
    unsigned int cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        unsigned int flags = (b == 0 ? B3_CHUNK_START : 0u) | (b == 3 ? (B3_CHUNK_END | B3_ROOT) : 0u);
        b3_compress(cv, row + b * 16, 64, flags);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) out[i] = cv[i];
}

// blake3 of a 64 B concat (two child hashes): single block.
__device__ __forceinline__ void b3_hash_pair(const unsigned int m[16], unsigned int out[8]) {
    unsigned int cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
    b3_compress(cv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT);
    #pragma unroll
    for (int i = 0; i < 8; i++) out[i] = cv[i];
}

// --- v3 walk primitives ---

__device__ __forceinline__ unsigned int v3_rho8(int acc, unsigned int tweak) {
    unsigned int z = (unsigned int)acc ^ tweak;
    z *= 0x9E3779B9u; z ^= z >> 16;
    z *= 0x85EBCA6Bu; z ^= z >> 13;
    return z & 0xffu;
}

// Gather one 64 KB tile (2048 canonical chunks) from the segmented blob into shared.
__device__ __forceinline__ void v3_load_tile(const unsigned long long* bases,
                                             const unsigned long long* prefix, unsigned int T,
                                             unsigned long long tile_index, unsigned int* s_tile32) {
    const unsigned long long chunk0 = tile_index * (unsigned long long)V3_TILE_CHUNKS;
    for (unsigned int c = threadIdx.x; c < V3_TILE_CHUNKS; c += blockDim.x) {
        unsigned long long idx = chunk0 + c;
        unsigned int lo = 0, hi = T;
        while (lo + 1 < hi) {
            unsigned int mid = (lo + hi) >> 1;
            if (prefix[mid] <= idx) lo = mid; else hi = mid;
        }
        const ulonglong2* q = (const ulonglong2*)bases[lo];
        unsigned long long b = (idx - prefix[lo]) * 2ULL;
        ulonglong2* dst = (ulonglong2*)(s_tile32 + c * 8);
        dst[0] = q[b];
        dst[1] = q[b + 1];
    }
}

// The walk body shared by grind and dump. Fits in EXACTLY 64 KB of dynamic shared (the
// tile; reused as the hash-tree scratch after the last step) with zero static shared — the
// Turing per-block ceiling. Each thread redundantly derives the offset chain in registers
// (8 mix64 per step) instead of a shared broadcast. When states_out != nullptr every state
// S_0..S_K is written there (row x of S_t at states_out + t*65536 + x*256) and each step's
// snippet to snippets_out (32 B per step); proof-build consumes the dump. The returned
// fold64(root_K) is valid on thread 0 ONLY.
__device__ __forceinline__ unsigned long long v3_walk_block(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K, unsigned long long seed,
    unsigned int* s_tile32, unsigned char* states_out, unsigned char* snippets_out) {
    const unsigned int x = threadIdx.x;

    // S_0: mix64 keystream per row (spec §4.2).
    unsigned int row4[V3_D4];
    {
        unsigned long long h = mix64(seed ^ (V3_S0_ROW_SALT + (unsigned long long)x));
        #pragma unroll
        for (int k4 = 0; k4 < V3_D4; k4++) { h = mix64(h); row4[k4] = (unsigned int)h; }
    }
    if (states_out) {
        unsigned int* dst = (unsigned int*)(states_out + (unsigned long long)x * V3_D);
        #pragma unroll
        for (int k4 = 0; k4 < V3_D4; k4++) dst[k4] = row4[k4];
    }

    unsigned long long off = mix64(seed ^ V3_OFFSET_FIRST_SALT) % n_tiles;

    for (unsigned int step = 1; step <= K; step++) {
        v3_load_tile(bases, prefix, T, off, s_tile32);
        __syncthreads();

        if (x == 0 && snippets_out) {
            unsigned int* sn = (unsigned int*)(snippets_out + (unsigned long long)(step - 1) * 32);
            #pragma unroll
            for (int w = 0; w < 8; w++) sn[w] = s_tile32[w];
        }
        // Next offset from the CURRENT tile's snippet (spec §4.3), derived by every thread.
        {
            unsigned long long sf = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) sf = mix64(sf ^ (unsigned long long)s_tile32[w]);
            off = mix64(seed ^ (unsigned long long)(step + 1) * V3_OFFSET_STEP_SALT ^ sf) % n_tiles;
        }

        // S_t[x][j] = rho8(dot_i8(row, col_j), tweak(step, x, j)) — fully unrolled dp4a.
        const unsigned int step_tweak = step * 0x9E3779B9u + x * 0xC2B2AE35u;
        unsigned int new4[V3_D4];
        #pragma unroll
        for (int j4 = 0; j4 < V3_D4; j4++) {
            unsigned int packed = 0;
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                const int j = j4 * 4 + jj;
                const uint4* col = (const uint4*)&s_tile32[j * V3_D4];
                int a0 = 0, a1 = 0, a2 = 0, a3 = 0;
                #pragma unroll
                for (int k16 = 0; k16 < V3_D4 / 4; k16++) {
                    const uint4 tv = col[k16];
                    a0 = __dp4a((int)row4[k16 * 4 + 0], (int)tv.x, a0);
                    a1 = __dp4a((int)row4[k16 * 4 + 1], (int)tv.y, a1);
                    a2 = __dp4a((int)row4[k16 * 4 + 2], (int)tv.z, a2);
                    a3 = __dp4a((int)row4[k16 * 4 + 3], (int)tv.w, a3);
                }
                packed |= v3_rho8((a0 + a1) + (a2 + a3),
                                  step_tweak + (unsigned int)j * 0x85EBCA6Bu) << (8 * jj);
            }
            new4[j4] = packed;
        }
        #pragma unroll
        for (int k4 = 0; k4 < V3_D4; k4++) row4[k4] = new4[k4];
        if (states_out) {
            unsigned int* dst =
                (unsigned int*)(states_out + (unsigned long long)step * V3_TILE_BYTES + (unsigned long long)x * V3_D);
            #pragma unroll
            for (int k4 = 0; k4 < V3_D4; k4++) dst[k4] = new4[k4];
        }
        __syncthreads();
    }

    // root_K: blake3 row leaves + complete depth-8 tree (spec §4.5-4.6), scratch = the tile
    // region (the last step's trailing barrier fenced all reads of it).
    b3_hash_row(row4, s_tile32 + x * 8);
    __syncthreads();
    unsigned int* src = s_tile32;
    unsigned int* dst = s_tile32 + V3_D * 8;
    for (unsigned int n = V3_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncthreads();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    return (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
}

// ============================================================================
// PoM v4 (D=32 re-walk). Byte-exact mirror of consensus/core/src/pom_v4.rs.
// One block of 32 threads per nonce; the moat is the K dependent 1 KB tile reads.
// ============================================================================
#define V4_D 32
#define V4_D4 (V4_D / 4)          // 8 uints per row/column
#define V4_TILE_BYTES 1024
#define V4_TILE_CHUNKS 32
static_assert(V4_D == 32, "PoM v4 requires D=32");

#define V4_S0_ROW_SALT       0x03421325594C3C51ULL
#define V4_OFFSET_FIRST_SALT 0x6D1CCF96AC4D76F9ULL
#define V4_OFFSET_STEP_SALT  0x89050E78D34609EFULL

// ─────────────────────────────────────────────────────────────────────────────
// PoM v5 (H15): context pad. Byte-exact mirror of src/pom_v5.rs / the node's pom_v5.rs.
// k_pad == 0 keeps the pure v4 walk (pre-gate); k_pad != 0 enables the pad steps.
// The pad tiles are NOT loaded from here — the host appends the filled pad buffer as an extra
// (bases, prefix) segment so an offset in [n_tiles, n_tiles + n_pad) is loaded by v4_load_tile
// exactly like a weight tile. Only the OFFSET derivation and the one-time pad fill live here.
// ─────────────────────────────────────────────────────────────────────────────
__device__ __forceinline__ unsigned long long v5_rotl(unsigned long long v, int r) { return (v << r) | (v >> (64 - r)); }

// Whether step `step` (1-based) reads a pad tile. Mirror of pom_v5::v5_is_pad_step (k_pad = pad_steps).
__device__ __forceinline__ bool v5_is_pad_step(unsigned int step, unsigned int K, unsigned int k_pad) {
    return (step * k_pad) / K != ((step - 1u) * k_pad) / K;
}

// Warp-wide fold of the walk state. Lane x contributes the first two words of its state row; the
// warp reduces them. Mirror of pom_v5::v5_state_fold (folds the first 8 bytes of each of the 32 rows).
__device__ __forceinline__ unsigned long long v5_state_fold(unsigned int w0, unsigned int w1, unsigned int x) {
    unsigned long long h = mix64((((unsigned long long)w1 << 32) | w0) ^ (unsigned long long)x);
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) h ^= __shfl_xor_sync(0xFFFFFFFFu, h, m);
    return h;
}

// PoM v5 context pad fill: entries [first, first + count), one thread per entry. Byte-exact mirror
// of pom_v5::pad_entry_into (ARX, POM_V5_P_ROUNDS rounds). `pad` is u32[*], entry i at pad + i*8.
extern "C" __global__ void pom_v5_pad_fill(
    unsigned int* pad, unsigned long long first, unsigned long long count,
    unsigned long long w0, unsigned long long w1, unsigned long long w2, unsigned long long w3,
    unsigned int rounds) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count) return;
    const unsigned long long i = first + t;
    unsigned long long a = w0, b = w1 ^ i, c = w2, d = w3;
    for (unsigned int r = 0; r < rounds; r++) {
        a += b; d ^= a; d = v5_rotl(d, 32);
        c += d; b ^= c; b = v5_rotl(b, 24);
        a += b; d ^= a; d = v5_rotl(d, 16);
        c += d; b ^= c; b = v5_rotl(b, 63);
    }
    unsigned int* o = pad + i * 8ULL;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(o), "r"((unsigned int)a), "r"((unsigned int)(a >> 32)),
                    "r"((unsigned int)b), "r"((unsigned int)(b >> 32)) : "memory");
    asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(o + 4), "r"((unsigned int)c), "r"((unsigned int)(c >> 32)),
                    "r"((unsigned int)d), "r"((unsigned int)(d >> 32)) : "memory");
#else
    o[0] = (unsigned int)a; o[1] = (unsigned int)(a >> 32);
    o[2] = (unsigned int)b; o[3] = (unsigned int)(b >> 32);
    o[4] = (unsigned int)c; o[5] = (unsigned int)(c >> 32);
    o[6] = (unsigned int)d; o[7] = (unsigned int)(d >> 32);
#endif
}

// One 1 KB tile (32 canonical chunks) into shared, one chunk per lane.
__device__ __forceinline__ void v4_load_tile(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long tile_index, unsigned int* s_tile, unsigned int lane) {
    const unsigned long long idx = tile_index * (unsigned long long)V4_TILE_CHUNKS + lane;
    unsigned int lo = 0, hi = T;
    while (lo + 1 < hi) { unsigned int mid = (lo + hi) >> 1; if (prefix[mid] <= idx) lo = mid; else hi = mid; }
    const ulonglong2* q = (const ulonglong2*)bases[lo];
    const unsigned long long b = (idx - prefix[lo]) * 2ULL;
    ulonglong2* dst = (ulonglong2*)(s_tile + lane * 8);
    dst[0] = q[b];
    dst[1] = q[b + 1];
}

// blake3 of a 32-byte state row (single partial block).
__device__ __forceinline__ void b3_hash_row32(const unsigned int row[8], unsigned int out[8]) {
    unsigned int cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
    unsigned int m[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) m[i] = row[i];
    #pragma unroll
    for (int i = 8; i < 16; i++) m[i] = 0u;
    b3_compress(cv, m, 32, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT);
    #pragma unroll
    for (int i = 0; i < 8; i++) out[i] = cv[i];
}

// Fast GPU BLAKE3 byte-gate verifier: hashes every 32-byte canonical chunk in VRAM and folds each
// 4096-chunk (128 KiB) group up 12 Merkle levels (carrying duplicate-last on partial tails, bit-for-bit
// identical to pom.rs::fold_levels(..., 12)). Host folds the tiny ~3 MiB level-12 output to R_T.
__device__ __forceinline__ void b3_fold2_regs(const unsigned int a[8], const unsigned int b[8], unsigned int out[8]) {
    unsigned int m[16];
    #pragma unroll
    for (int i = 0; i < 8; i++) m[i] = a[i];
    #pragma unroll
    for (int i = 0; i < 8; i++) m[8 + i] = b[i];
    unsigned int cv[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) cv[i] = B3_IV[i];
    b3_compress(cv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT);
    #pragma unroll
    for (int i = 0; i < 8; i++) out[i] = cv[i];
}

__device__ __forceinline__ void b3_load_hash_chunk(
    const unsigned long long* __restrict__ bases,
    const unsigned long long* __restrict__ prefix,
    unsigned int n_tensors,
    unsigned int& lo,
    unsigned long long c,
    unsigned int out[8]) {
    while (lo + 1u < n_tensors && prefix[lo + 1u] <= c) lo++;
    const uint4* ptr = (const uint4*)(bases[lo] + (c - prefix[lo]) * 32ULL);
    const uint4 a = ptr[0], b = ptr[1];
    unsigned int row[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    b3_hash_row32(row, out);
}

extern "C" __global__ void __launch_bounds__(512) pom_verify_level12_b3(
    const unsigned long long* __restrict__ bases,
    const unsigned long long* __restrict__ prefix,
    unsigned int n_tensors,
    unsigned long long n_chunks,
    unsigned int* __restrict__ out_hashes) {
    const unsigned long long group = (unsigned long long)blockIdx.x;
    const unsigned long long base_c = group << 12;
    if (base_c >= n_chunks) return;
    const unsigned int count = (unsigned int)min(4096ULL, n_chunks - base_c);
    const unsigned int tid = threadIdx.x; // 0..511
    __shared__ unsigned int sh[512 * 8];  // 16 KiB

    const unsigned long long c0 = base_c + (unsigned long long)tid * 8ULL;
    const unsigned long long end_c = base_c + (unsigned long long)count;
    if (c0 < end_c) {
        unsigned int lo = 0, hi = n_tensors;
        while (lo + 1u < hi) {
            unsigned int mid = (lo + hi) >> 1;
            if (prefix[mid] <= c0) lo = mid; else hi = mid;
        }
        const unsigned int live = (unsigned int)min(8ULL, end_c - c0);
        unsigned int h0[8], h1[8], p0[8], p1[8], q0[8], q1[8];
        if (live == 8u) {
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 0u, h0);
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 1u, h1);
            b3_fold2_regs(h0, h1, p0);
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 2u, h0);
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 3u, h1);
            b3_fold2_regs(h0, h1, p1);
            b3_fold2_regs(p0, p1, q0);
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 4u, h0);
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 5u, h1);
            b3_fold2_regs(h0, h1, p0);
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 6u, h0);
            b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 7u, h1);
            b3_fold2_regs(h0, h1, p1);
            b3_fold2_regs(p0, p1, q1);
            b3_fold2_regs(q0, q1, p0);
        } else {
            // Partial tail (at most 1 thread in the entire model): duplicate-last carry across 3 levels.
            unsigned int l1[4][8];
            const unsigned int n1 = (live + 1u) >> 1;
            for (unsigned int k = 0; k < n1; k++) {
                b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 2u * k, h0);
                if (2u * k + 1u < live) {
                    b3_load_hash_chunk(bases, prefix, n_tensors, lo, c0 + 2u * k + 1u, h1);
                    b3_fold2_regs(h0, h1, l1[k]);
                } else {
                    b3_fold2_regs(h0, h0, l1[k]);
                }
            }
            const unsigned int n2 = (n1 + 1u) >> 1;
            b3_fold2_regs(l1[0], (1u < n1) ? l1[1] : l1[0], q0);
            if (n2 > 1u) {
                b3_fold2_regs(l1[2], (3u < n1) ? l1[3] : l1[2], q1);
                b3_fold2_regs(q0, q1, p0);
            } else {
                b3_fold2_regs(q0, q0, p0);
            }
        }
        #pragma unroll
        for (int w = 0; w < 8; w++) sh[tid * 8 + w] = p0[w];
    }
    __syncthreads();

    unsigned int n = (count + 7u) >> 3;
    for (int lvl = 3; lvl < 12; lvl++) {
        const unsigned int out_n = (n + 1u) >> 1;
        unsigned int cv[8];
        if (tid < out_n) {
            unsigned int m[16];
            #pragma unroll
            for (int w = 0; w < 8; w++) m[w] = sh[(2u * tid) * 8u + w];
            const unsigned int r_idx = (2u * tid + 1u < n) ? (2u * tid + 1u) : (2u * tid);
            #pragma unroll
            for (int w = 0; w < 8; w++) m[8 + w] = sh[r_idx * 8u + w];
            #pragma unroll
            for (int w = 0; w < 8; w++) cv[w] = B3_IV[w];
            b3_compress(cv, m, 64, B3_CHUNK_START | B3_CHUNK_END | B3_ROOT);
        }
        __syncthreads();
        if (tid < out_n) {
            #pragma unroll
            for (int w = 0; w < 8; w++) sh[tid * 8u + w] = cv[w];
        }
        __syncthreads();
        n = out_n;
    }
    if (tid < 8u) out_hashes[group * 8ULL + tid] = sh[tid];
}

// fold64(v4_state_root(S_K)); valid on thread 0 only.
__device__ __forceinline__ unsigned long long v4_walk_block(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K, unsigned long long seed, unsigned int* s_tile,
    unsigned long long n_pad, unsigned int k_pad) {
    const unsigned int x = threadIdx.x;   // state row, 0..31

    // S_0: mix64 keystream per row.
    unsigned int row4[V4_D4];
    {
        unsigned long long h = mix64(seed ^ (V4_S0_ROW_SALT + (unsigned long long)x));
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); row4[k4] = (unsigned int)h; }
    }

    unsigned long long off = mix64(seed ^ V4_OFFSET_FIRST_SALT) % n_tiles;

    for (unsigned int step = 1; step <= K; step++) {
        v4_load_tile(bases, prefix, T, off, s_tile, x);
        __syncwarp();

        // No successor is consumed after the final transition. Avoid the last serial eight-mix
        // snippet fold and 64-bit modulo; this condition is uniform across the block.
        if (step < K) {
            unsigned long long sf = 0;
            #pragma unroll
            for (int w = 0; w < 8; w++) sf = mix64(sf ^ (unsigned long long)s_tile[w]);
            // PoM v5: the offset also folds in the walk state and routes some steps to the pad.
            const unsigned long long hs = k_pad != 0u ? v5_state_fold(row4[0], row4[1], x) : 0ULL;
            const unsigned long long raw = mix64(seed ^ (unsigned long long)(step + 1) * V4_OFFSET_STEP_SALT ^ sf ^ hs);
            off = v5_is_pad_step(step + 1, K, k_pad) ? n_tiles + raw % n_pad : raw % n_tiles;
        }

        // Transition: this thread's new row = rho(row . tile_col_j) for j in 0..32.
        const unsigned int step_tweak = step * 0x9E3779B9u + x * 0xC2B2AE35u;
        unsigned int new4[V4_D4];
        #pragma unroll
        for (int j4 = 0; j4 < V4_D4; j4++) {
            unsigned int packed = 0;
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                const int j = j4 * 4 + jj;
                const unsigned int* col = &s_tile[j * V4_D4];   // column j = 32 bytes
                int acc = 0;
                #pragma unroll
                for (int k = 0; k < V4_D4; k++) acc = __dp4a((int)row4[k], (int)col[k], acc);
                packed |= (unsigned int)v3_rho8(acc, step_tweak + (unsigned int)j * 0x85EBCA6Bu) << (8 * jj);
            }
            new4[j4] = packed;
        }
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = new4[k4];
        __syncwarp();
    }

    // root_K: 32 blake3 row leaves + complete depth-5 tree (scratch reuses the tile region).
    b3_hash_row32(row4, s_tile + x * 8);
    __syncwarp();
    unsigned int* src = s_tile;
    unsigned int* dst = s_tile + V4_D * 8;
    for (unsigned int n = V4_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncwarp();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    return (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
}

// v4 grind: one block of 32 threads per nonce. Dynamic shared = 2 KB (tile + fold scratch).
extern "C" __global__ void pom_mine_v4_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned long long* h10_seeds, unsigned int h10,
    unsigned long long* winner, unsigned long long n_pad, unsigned int k_pad) {
    extern __shared__ unsigned int s_shared[];
    if ((unsigned long long)blockIdx.x >= n_nonces) return;
    const unsigned long long nonce = nonce_base + blockIdx.x;
    // Select/load the already-produced H10 seed on lane 0 and broadcast; pre-H10 retains the cheap
    // reversible fold on lane 0. Every lane then starts from the identical consensus seed.
    unsigned long long seed = ((threadIdx.x & 31u) == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, blockIdx.x, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);
    const unsigned long long fin = v4_walk_block(bases, prefix, T, n_tiles, K, seed, s_shared, n_pad, k_pad);
    if (threadIdx.x == 0) {
        unsigned long long pv[4];
        pom_pow_fold(fin, p0, p1, p2, p3, pv);
        // Store the batch-relative index, not the physical nonce. Besides making the atomic value
        // smaller, this leaves ULLONG_MAX exclusively as the no-winner sentinel even when the
        // legitimate physical nonce itself is ULLONG_MAX.
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, (unsigned long long)blockIdx.x);
    }
}

// ============================================================================
// PoM v4 tensor-core solver (chase + pipelined IMMA walk).
//
// The v4 offset chain depends ONLY on tile snippets (the first 32 B of each
// tile), never on the walk state — so the tile sequence can be resolved ahead
// of the matmul chain:
//   1) pom_mine_v4_chase: one thread per nonce follows the snippet chain and
//      records all K tile offsets (u32 each; n_tiles < 2^32 for any real model).
//   2) pom_mine_v4_tc: one warp per nonce (4 warps/block) walks the state with
//      a depth-3 cp.async tile pipeline (the matmul never waits on DRAM) and
//      computes each 32x32x32 int8 step on tensor cores: 2 A-fragments x
//      4 B-fragments = 8 mma.sync.m16n8k32.s8 per step. The state lives in a
//      1 KB shared buffer per warp; A-fragments are read directly from it with
//      destination-lane indexing (a shfl of a runtime-indexed register array
//      evaluates the index in the SOURCE lane — validated the hard way).
//
// mma.sync.m16n8k32.s8 needs sm_80+; below that the tc kernel compiles to a
// stub and the host dispatches the classic pom_mine_v4 instead. Byte-exact vs
// the host walk (bench gate: 2048/2048 nonces, and the lockstep test below).
// Measured on a 5070 Ti vs pom_mine_v4: +35% (2.80 vs 2.07 Mh/s, 6 GB blob).
// ============================================================================

__device__ __forceinline__ const ulonglong2* v4_chunk_addr(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long tile_index, unsigned int lane) {
    const unsigned long long idx = tile_index * (unsigned long long)V4_TILE_CHUNKS + lane;
    unsigned int lo = 0, hi = T;
    while (lo + 1 < hi) { unsigned int mid = (lo + hi) >> 1; if (prefix[mid] <= idx) lo = mid; else hi = mid; }
    const ulonglong2* q = (const ulonglong2*)bases[lo];
    return q + (idx - prefix[lo]) * 2ULL;
}

// Sidecar experiment helpers. These deliberately have distinct names from the NCF helpers below:
// the production kernels and their generated code remain untouched until the sidecar path has passed
// exactness and performance gates. `inv_n` is floor((2^64-1) / n), matching v4_barrett_mod; the
// quotient can undershoot by at most one, so one conditional subtraction is exact.
__device__ __forceinline__ unsigned long long v4_sidecar_barrett_mod(
    unsigned long long x, unsigned long long n, unsigned long long inv_n) {
    const unsigned long long q = __umul64hi(x, inv_n);
    unsigned long long r = x - q * n;
    if (r >= n) r -= n;
    return r;
}

// Resolve a canonical chunk through the same model-owned bucket LUT as NCF. The LUT entry is a
// lower-bound segment hint; the short forward walk makes the answer identical to v4_chunk_addr's
// binary search, including chunks near tensor boundaries.
__device__ __forceinline__ const ulonglong2* v4_sidecar_chunk_addr_lut(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    const unsigned short* lut, unsigned int lut_sh,
    unsigned long long tile_index, unsigned int lane) {
    const unsigned long long idx = tile_index * (unsigned long long)V4_TILE_CHUNKS + lane;
    unsigned int lo = __ldg(&lut[idx >> lut_sh]);
    while (lo + 1 < T && __ldg(&prefix[lo + 1]) <= idx) lo++;
    const ulonglong2* q = (const ulonglong2*)bases[lo];
    return q + (idx - prefix[lo]) * 2ULL;
}

// Build one canonical snippet_fold per complete 1 KiB tile. One thread reads only the tile's first
// 32-byte chunk and writes one u64, so the persistent sidecar costs exactly model_bytes / 128
// (0.78125%) for the complete-tile portion of the canonical blob. Build once per model/prefix layout,
// on the same stream that will consume it; never share it across model generations by size alone.
extern "C" __global__ void pom_build_v4_snippet_folds_lut(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, const unsigned short* lut, unsigned int lut_sh,
    unsigned long long* snippet_folds) {
    const unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n_tiles) return;
    const ulonglong2* q = v4_sidecar_chunk_addr_lut(bases, prefix, T, lut, lut_sh, i, 0);
    const ulonglong2 c0 = q[0], c1 = q[1];
    unsigned long long sf = 0;
    sf = mix64(sf ^ (unsigned int)(c0.x)); sf = mix64(sf ^ (unsigned int)(c0.x >> 32));
    sf = mix64(sf ^ (unsigned int)(c0.y)); sf = mix64(sf ^ (unsigned int)(c0.y >> 32));
    sf = mix64(sf ^ (unsigned int)(c1.x)); sf = mix64(sf ^ (unsigned int)(c1.x >> 32));
    sf = mix64(sf ^ (unsigned int)(c1.y)); sf = mix64(sf ^ (unsigned int)(c1.y >> 32));
    snippet_folds[i] = sf;
}

// ============================================================================
// Classic-class walk with a cheap next-offset derivation (cards without int8 tensor cores).
//
// On Pascal a 32-bit multiply is three XMAD steps and a 64-bit multiply about a dozen, so in
// v4_walk_block the next-offset arithmetic of a step (eight mix64 of the snippet fold, a 64-bit
// modulo, two divisions of the pad schedule: 604 instructions, 294 of them XMAD, sm_61) costs
// as much as the 32x32x32 int8 transition itself (739 instructions). This variant gives the same
// offsets, byte for byte:
//   - the snippet fold of a WEIGHT tile is read from the per-tile table of
//     pom_build_v4_snippet_folds_lut (it depends on the tile only); a pad tile is folded as before;
//   - x mod n uses the reciprocal (v4_sidecar_barrett_mod, exact for every n >= 1);
//   - the pad schedule keeps (step * k_pad) mod K in a counter: a step is a pad step exactly when
//     ((step - 1) * k_pad mod K) + k_pad >= K, which is the floor-change test of v5_is_pad_step
//     for k_pad <= K (larger k_pad takes the division form).
// The transition, the state fold and the final hash are those of v4_walk_block.
// The host cross-checks this kernel against pom_mine_v4_seeded on real work before it uses it.
// ============================================================================
// x mod n for n <= 2^31, with inv_n = floor((2^64-1) / n). The quotient estimate is short by at most one, so the
// remainder before the correction is below 2n <= 2^32: its low 32 bits are the whole of it.
__device__ __forceinline__ unsigned int v4_mod_u31(unsigned long long x, unsigned int n, unsigned long long inv_n) {
    const unsigned int q = (unsigned int)__umul64hi(x, inv_n);
    unsigned int r = (unsigned int)x - q * n;
    if (r >= n) r -= n;
    return r;
}

__device__ __forceinline__ unsigned long long v4_walk_block_sf(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K, unsigned long long seed, unsigned int* s_tile,
    unsigned long long n_pad, unsigned int k_pad,
    const unsigned long long* snippet_folds, unsigned long long inv_n, unsigned long long inv_p,
    const unsigned short* lut, unsigned int lut_sh, unsigned long long n_fold) {
    const unsigned int x = threadIdx.x;   // state row, 0..31

    unsigned int row4[V4_D4];
    {
        unsigned long long h = mix64(seed ^ (V4_S0_ROW_SALT + (unsigned long long)x));
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); row4[k4] = (unsigned int)h; }
    }

    unsigned long long off = v4_mod_u31(mix64(seed ^ V4_OFFSET_FIRST_SALT), (unsigned int)n_tiles, inv_n);
    const bool pad_counter = k_pad <= K;
    unsigned int pad_acc = (k_pad == K) ? 0u : k_pad;   // (1 * k_pad) mod K when k_pad <= K
    unsigned long long step_salt = V4_OFFSET_STEP_SALT;  // step * V4_OFFSET_STEP_SALT, kept as a running sum

    for (unsigned int step = 1; step <= K; step++) {
        if (lut != nullptr) {
            // Segment of this lane's chunk from the bucket table (a lower-bound hint and a short walk:
            // the same segment the binary search of v4_load_tile finds).
            const ulonglong2* q = v4_sidecar_chunk_addr_lut(bases, prefix, T, lut, lut_sh, off, x);
            ulonglong2* dst = (ulonglong2*)(s_tile + x * 8);
            dst[0] = q[0];
            dst[1] = q[1];
        } else {
            v4_load_tile(bases, prefix, T, off, s_tile, x);
        }
        __syncwarp();
        step_salt += V4_OFFSET_STEP_SALT;                // now (step + 1) * V4_OFFSET_STEP_SALT

        if (step < K) {
            unsigned long long sf;
            if (off < n_fold) {
                sf = __ldg(&snippet_folds[off]);
            } else {
                sf = 0;
                #pragma unroll
                for (int w = 0; w < 8; w++) sf = mix64(sf ^ (unsigned long long)s_tile[w]);
            }
            const unsigned long long hs = k_pad != 0u ? v5_state_fold(row4[0], row4[1], x) : 0ULL;
            const unsigned long long raw = mix64(seed ^ step_salt ^ sf ^ hs);
            bool pad;
            if (pad_counter) {
                const unsigned int t = pad_acc + k_pad;
                pad = t >= K;
                pad_acc = pad ? t - K : t;
            } else {
                pad = v5_is_pad_step(step + 1, K, k_pad);
            }
            // One reduction with the divisor of this step (both are <= 2^31: host condition).
            const unsigned int r = v4_mod_u31(raw, pad ? (unsigned int)n_pad : (unsigned int)n_tiles, pad ? inv_p : inv_n);
            off = pad ? n_tiles + r : (unsigned long long)r;
        }

        const unsigned int step_tweak = step * 0x9E3779B9u + x * 0xC2B2AE35u;
        unsigned int new4[V4_D4];
        #pragma unroll
        for (int j4 = 0; j4 < V4_D4; j4++) {
            unsigned int packed = 0;
            #pragma unroll
            for (int jj = 0; jj < 4; jj++) {
                const int j = j4 * 4 + jj;
                const unsigned int* col = &s_tile[j * V4_D4];
                int acc = 0;
                #pragma unroll
                for (int k = 0; k < V4_D4; k++) acc = __dp4a((int)row4[k], (int)col[k], acc);
                packed |= (unsigned int)v3_rho8(acc, step_tweak + (unsigned int)j * 0x85EBCA6Bu) << (8 * jj);
            }
            new4[j4] = packed;
        }
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = new4[k4];
        __syncwarp();
    }

    b3_hash_row32(row4, s_tile + x * 8);
    __syncwarp();
    unsigned int* src = s_tile;
    unsigned int* dst = s_tile + V4_D * 8;
    for (unsigned int n = V4_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncwarp();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    return (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
}

// Same launch shape and arguments as pom_mine_v4_seeded, plus the snippet-fold table of the weight
// tiles, the two reciprocals floor((2^64-1) / n_tiles), floor((2^64-1) / n_pad) (0 without a pad) and the
// bucket table of the segment map in use (lut may be null: binary search as in v4_load_tile).
// n_fold = entries in the table (n_tiles, or n_tiles + n_pad when it covers the pad); a tile beyond it is
// folded in the kernel. The caller guarantees 0 < n_tiles <= 2^31 and n_pad <= 2^31.
extern "C" __global__ void pom_mine_v4_classic_sf_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned long long* h10_seeds, unsigned int h10,
    unsigned long long* winner, unsigned long long n_pad, unsigned int k_pad,
    const unsigned long long* snippet_folds, unsigned long long inv_n, unsigned long long inv_p,
    const unsigned short* lut, unsigned int lut_sh, unsigned long long n_fold) {
    extern __shared__ unsigned int s_shared[];
    if ((unsigned long long)blockIdx.x >= n_nonces) return;
    const unsigned long long nonce = nonce_base + blockIdx.x;
    unsigned long long seed = ((threadIdx.x & 31u) == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, blockIdx.x, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);
    const unsigned long long fin = v4_walk_block_sf(bases, prefix, T, n_tiles, K, seed, s_shared, n_pad, k_pad,
                                                    snippet_folds, inv_n, inv_p, lut, lut_sh, n_fold);
    if (threadIdx.x == 0) {
        unsigned long long pv[4];
        pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, (unsigned long long)blockIdx.x);
    }
}

// Check kernels: the two walks with every nonce's final 64-bit value written to winner[blockIdx.x]
// instead of the target test (same arguments as their mining twins; the target words are ignored and
// `winner` must hold n_nonces entries). The host compares both walks nonce by nonce on a real batch
// before it trusts the faster one.
extern "C" __global__ void pom_check_v4_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned long long* h10_seeds, unsigned int h10,
    unsigned long long* winner, unsigned long long n_pad, unsigned int k_pad) {
    extern __shared__ unsigned int s_shared[];
    if ((unsigned long long)blockIdx.x >= n_nonces) return;
    const unsigned long long nonce = nonce_base + blockIdx.x;
    // Select/load the already-produced H10 seed on lane 0 and broadcast; pre-H10 retains the cheap
    // reversible fold on lane 0. Every lane then starts from the identical consensus seed.
    unsigned long long seed = ((threadIdx.x & 31u) == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, blockIdx.x, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);
    const unsigned long long fin = v4_walk_block(bases, prefix, T, n_tiles, K, seed, s_shared, n_pad, k_pad);
    if (threadIdx.x == 0) winner[blockIdx.x] = fin;
}

extern "C" __global__ void pom_check_v4_classic_sf_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned long long* h10_seeds, unsigned int h10,
    unsigned long long* winner, unsigned long long n_pad, unsigned int k_pad,
    const unsigned long long* snippet_folds, unsigned long long inv_n, unsigned long long inv_p,
    const unsigned short* lut, unsigned int lut_sh, unsigned long long n_fold) {
    extern __shared__ unsigned int s_shared[];
    if ((unsigned long long)blockIdx.x >= n_nonces) return;
    const unsigned long long nonce = nonce_base + blockIdx.x;
    unsigned long long seed = ((threadIdx.x & 31u) == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, blockIdx.x, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);
    const unsigned long long fin = v4_walk_block_sf(bases, prefix, T, n_tiles, K, seed, s_shared, n_pad, k_pad,
                                                    snippet_folds, inv_n, inv_p, lut, lut_sh, n_fold);
    if (threadIdx.x == 0) winner[blockIdx.x] = fin;
}

// Experimental sidecar chase. Output is intentionally byte/layout compatible with
// pom_mine_v4_chase_seeded: step-major u32 offsets [K][n_nonces], ready for either the unchanged
// pom_mine_v4_tc_seeded consumer or the LUT consumer below. Unlike the old chase it never searches
// model segments or re-reads snippets; its only dependent memory access is snippet_folds[off].
// The caller must guarantee n_tiles != 0, n_tiles <= UINT32_MAX, and inv_n = UINT64_MAX / n_tiles.
extern "C" __global__ void pom_mine_v4_chase_sidecar_seeded(
    const unsigned long long* snippet_folds, unsigned long long n_tiles,
    unsigned long long inv_n, unsigned int K,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_, unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned long long* h10_seeds, unsigned int h10,
    unsigned int* offsets) {
    const unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n_nonces) return;
    const unsigned long long nonce = nonce_base + i;
    const unsigned long long seed =
        pom_seed_fold_era(h10, h10_seeds, i, nonce, time_, s0, s1, s2, s3);
    unsigned long long off = v4_sidecar_barrett_mod(
        mix64(seed ^ V4_OFFSET_FIRST_SALT), n_tiles, inv_n);
    for (unsigned int step = 1; step <= K; step++) {
        offsets[(unsigned long long)(step - 1) * n_nonces + i] = (unsigned int)off;
        if (step == K) break;
        const unsigned long long sf = __ldg(&snippet_folds[off]);
        off = v4_sidecar_barrett_mod(
            mix64(seed ^ (unsigned long long)(step + 1) * V4_OFFSET_STEP_SALT ^ sf),
            n_tiles, inv_n);
    }
}

extern "C" __global__ void pom_mine_v4_chase_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_, unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned long long* h10_seeds, unsigned int h10,
    unsigned int* offsets /* step-major [K][n_nonces] for coalesced chase stores */) {
    const unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n_nonces) return;
    const unsigned long long nonce = nonce_base + i;
    // One thread owns one nonce in the chase. H10 seeds were produced by the dense seed pre-pass;
    // broadcasting lane 0 here would incorrectly give 31 distinct nonces the same offset chain.
    const unsigned long long seed =
        pom_seed_fold_era(h10, h10_seeds, i, nonce, time_, s0, s1, s2, s3);
    unsigned long long off = mix64(seed ^ V4_OFFSET_FIRST_SALT) % n_tiles;
    for (unsigned int step = 1; step <= K; step++) {
        // Step-major layout makes every chase warp's stores contiguous. The TC consumer performs
        // one uniform read per nonce/step either way, so this removes the old 1 KiB store stride
        // without making its access pattern worse.
        offsets[(unsigned long long)(step - 1) * n_nonces + i] = (unsigned int)off;
        if (step == K) break; // the walk consumes K offsets; offset K+1 is never observed
        const ulonglong2* q = v4_chunk_addr(bases, prefix, T, off, 0);
        const ulonglong2 c0 = q[0], c1 = q[1];
        unsigned long long sf = 0;
        sf = mix64(sf ^ (unsigned int)(c0.x)); sf = mix64(sf ^ (unsigned int)(c0.x >> 32));
        sf = mix64(sf ^ (unsigned int)(c0.y)); sf = mix64(sf ^ (unsigned int)(c0.y >> 32));
        sf = mix64(sf ^ (unsigned int)(c1.x)); sf = mix64(sf ^ (unsigned int)(c1.x >> 32));
        sf = mix64(sf ^ (unsigned int)(c1.y)); sf = mix64(sf ^ (unsigned int)(c1.y >> 32));
        off = mix64(seed ^ (unsigned long long)(step + 1) * V4_OFFSET_STEP_SALT ^ sf) % n_tiles;
    }
}

#if __CUDA_ARCH__ >= 800

#ifndef V4_TC_WARPS
#define V4_TC_WARPS 4    // nonces (warps) per block
#endif
#ifndef V4_TC_PIPE
#define V4_TC_PIPE  3    // cp.async tile buffers per warp
#endif

__device__ __forceinline__ void v4_cp_async16(void* smem_dst, const void* gmem_src) {
    unsigned long long sdst = __cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sdst), "l"(gmem_src));
}

__device__ __forceinline__ void v4_tile_cp_async(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long tile_index, unsigned int* s_tile, unsigned int lane) {
    const ulonglong2* q = v4_chunk_addr(bases, prefix, T, tile_index, lane);
    ulonglong2* dst = (ulonglong2*)(s_tile + lane * 8);
    v4_cp_async16(dst, q);
    v4_cp_async16(dst + 1, q + 1);
}

// One v4 step on tensor cores. s_state = 256-word shared state (row r = words r*8..r*8+7,
// same packed layout as the host); s_tile = the 1 KB column-major tile.
__device__ __forceinline__ void v4_imma_step(
    unsigned int* s_state, const unsigned int* s_tile, unsigned int step, unsigned int x) {
    const unsigned int gid = x >> 2, tig = x & 3u;
    unsigned int a[2][4];
    #pragma unroll
    for (unsigned int g = 0; g < 2; g++) {
        const unsigned int r0 = g * 16u + gid, r1 = r0 + 8u;
        a[g][0] = s_state[r0 * 8u + tig];
        a[g][1] = s_state[r1 * 8u + tig];
        a[g][2] = s_state[r0 * 8u + tig + 4u];
        a[g][3] = s_state[r1 * 8u + tig + 4u];
    }
    __syncwarp();   // every lane read the old state before anyone overwrites it
    unsigned short* s_state16 = (unsigned short*)s_state;
    const unsigned int step_base = step * 0x9E3779B9u;
    #pragma unroll
    for (unsigned int cg = 0; cg < 4; cg++) {
        const unsigned int cb = (cg * 8u + gid) * 8u;
        const unsigned int b0 = s_tile[cb + tig];
        const unsigned int b1 = s_tile[cb + tig + 4u];
        #pragma unroll
        for (unsigned int g = 0; g < 2; g++) {
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a[g][0]), "r"(a[g][1]), "r"(a[g][2]), "r"(a[g][3]), "r"(b0), "r"(b1));
            const unsigned int r0 = g * 16u + gid, r1 = r0 + 8u;
            const unsigned int j0 = cg * 8u + tig * 2u;
            const unsigned int tw0 = step_base + r0 * 0xC2B2AE35u + j0 * 0x85EBCA6Bu;
            const unsigned int tw1 = step_base + r1 * 0xC2B2AE35u + j0 * 0x85EBCA6Bu;
            s_state16[r0 * 16u + (j0 >> 1)] =
                (unsigned short)(v3_rho8(c0, tw0) | (v3_rho8(c1, tw0 + 0x85EBCA6Bu) << 8));
            s_state16[r1 * 16u + (j0 >> 1)] =
                (unsigned short)(v3_rho8(c2, tw1) | (v3_rho8(c3, tw1 + 0x85EBCA6Bu) << 8));
        }
    }
    __syncwarp();
}

extern "C" __global__ void pom_mine_v4_tc_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned int* offsets, const unsigned long long* h10_seeds,
    unsigned int h10, unsigned long long* winner) {
    extern __shared__ unsigned int s_shared[];
    const unsigned int w = threadIdx.x >> 5;
    const unsigned long long i = (unsigned long long)blockIdx.x * V4_TC_WARPS + w;
    if (i >= n_nonces) return;
    const unsigned int x = threadIdx.x & 31u;
    unsigned int* s_buf = s_shared + w * (256u * (V4_TC_PIPE + 1));
    unsigned int* s_state = s_buf + 256u * V4_TC_PIPE;
    const unsigned long long nonce = nonce_base + i;
    // Select/load the already-produced H10 seed on lane 0 and broadcast; pre-H10 retains the cheap
    // reversible fold on lane 0. Every lane then starts from the identical consensus seed.
    unsigned long long seed = ((threadIdx.x & 31u) == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, i, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);
    // Start the cold random tile reads first, then build S_0 while cp.async is in flight.
    #pragma unroll
    for (unsigned int p = 0; p < V4_TC_PIPE - 1; p++) {
        if (p < K) {
            const unsigned int off = offsets[(unsigned long long)p * n_nonces + i];
            v4_tile_cp_async(bases, prefix, T, off, s_buf + p * 256u, x);
        }
        asm volatile("cp.async.commit_group;");
    }
    // S_0 straight into the shared state (spec keystream, same packing as the host).
    { unsigned long long h = mix64(seed ^ (V4_S0_ROW_SALT + (unsigned long long)x));
      #pragma unroll
      for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); s_state[x * 8u + k4] = (unsigned int)h; } }
    __syncwarp();

    for (unsigned int step = 1; step <= K; step++) {
        unsigned int* cur = s_buf + ((step - 1u) % V4_TC_PIPE) * 256u;
        asm volatile("cp.async.wait_group %0;" :: "n"(V4_TC_PIPE - 2));
        __syncwarp();
        if (step + V4_TC_PIPE - 2 < K) {
            const unsigned int off = offsets[
                (unsigned long long)(step + V4_TC_PIPE - 2) * n_nonces + i];
            v4_tile_cp_async(bases, prefix, T, off,
                             s_buf + ((step + V4_TC_PIPE - 2u) % V4_TC_PIPE) * 256u, x);
        }
        asm volatile("cp.async.commit_group;");
        v4_imma_step(s_state, cur, step, x);
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();

    // root_K + fold, verbatim reference tail (row regs restored from the shared state).
    unsigned int row4[V4_D4];
    #pragma unroll
    for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = s_state[x * 8u + k4];
    unsigned int* s_tile = s_buf;
    b3_hash_row32(row4, s_tile + x * 8);
    __syncwarp();
    unsigned int* src = s_tile; unsigned int* dst = s_tile + V4_D * 8;
    for (unsigned int n = V4_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncwarp();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    if (x == 0) {
        const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
        unsigned long long pv[4];
        pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i);
    }
}

#else   // __CUDA_ARCH__ < 800: no int8 mma — stub so the module still loads; the host
        // checks compute capability and dispatches pom_mine_v4 instead.
extern "C" __global__ void pom_mine_v4_tc_seeded(
    const unsigned long long*, const unsigned long long*, unsigned int, unsigned int,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, const unsigned int*, const unsigned long long*,
    unsigned int, unsigned long long*) {}
#endif

// Optional TC consumer for the sidecar chase. This is a separate symbol so the established
// pom_mine_v4_tc_seeded ABI/SASS remains the control. It consumes the exact same step-major offsets,
// but replaces every per-lane prefix binary search on the full-tile fetch path with the model-owned
// lower-bound LUT used to construct the sidecar.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void v4_sidecar_tile_cp_async_lut(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    const unsigned short* lut, unsigned int lut_sh,
    unsigned long long tile_index, unsigned int* s_tile, unsigned int lane) {
    const ulonglong2* q = v4_sidecar_chunk_addr_lut(
        bases, prefix, T, lut, lut_sh, tile_index, lane);
    ulonglong2* dst = (ulonglong2*)(s_tile + lane * 8);
    v4_cp_async16(dst, q);
    v4_cp_async16(dst + 1, q + 1);
}

extern "C" __global__ void pom_mine_v4_tc_sidecar_lut_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned int* offsets, const unsigned short* lut, unsigned int lut_sh,
    const unsigned long long* h10_seeds, unsigned int h10, unsigned long long* winner) {
    extern __shared__ unsigned int s_shared[];
    const unsigned int w = threadIdx.x >> 5;
    const unsigned long long i = (unsigned long long)blockIdx.x * V4_TC_WARPS + w;
    if (i >= n_nonces) return;
    const unsigned int x = threadIdx.x & 31u;
    unsigned int* s_buf = s_shared + w * (256u * (V4_TC_PIPE + 1));
    unsigned int* s_state = s_buf + 256u * V4_TC_PIPE;
    const unsigned long long nonce = nonce_base + i;
    unsigned long long seed = (x == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, i, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);

    #pragma unroll
    for (unsigned int p = 0; p < V4_TC_PIPE - 1; p++) {
        if (p < K) {
            const unsigned int off = offsets[(unsigned long long)p * n_nonces + i];
            v4_sidecar_tile_cp_async_lut(
                bases, prefix, T, lut, lut_sh, off, s_buf + p * 256u, x);
        }
        asm volatile("cp.async.commit_group;");
    }
    { unsigned long long h = mix64(seed ^ (V4_S0_ROW_SALT + (unsigned long long)x));
      #pragma unroll
      for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); s_state[x * 8u + k4] = (unsigned int)h; } }
    __syncwarp();

    for (unsigned int step = 1; step <= K; step++) {
        unsigned int* cur = s_buf + ((step - 1u) % V4_TC_PIPE) * 256u;
        asm volatile("cp.async.wait_group %0;" :: "n"(V4_TC_PIPE - 2));
        __syncwarp();
        if (step + V4_TC_PIPE - 2 < K) {
            const unsigned int off = offsets[
                (unsigned long long)(step + V4_TC_PIPE - 2) * n_nonces + i];
            v4_sidecar_tile_cp_async_lut(
                bases, prefix, T, lut, lut_sh, off,
                s_buf + ((step + V4_TC_PIPE - 2u) % V4_TC_PIPE) * 256u, x);
        }
        asm volatile("cp.async.commit_group;");
        v4_imma_step(s_state, cur, step, x);
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();

    unsigned int row4[V4_D4];
    #pragma unroll
    for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = s_state[x * 8u + k4];
    unsigned int* s_tile = s_buf;
    b3_hash_row32(row4, s_tile + x * 8);
    __syncwarp();
    unsigned int* src = s_tile; unsigned int* dst = s_tile + V4_D * 8;
    for (unsigned int n = V4_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncwarp();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    if (x == 0) {
        const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
        unsigned long long pv[4];
        pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i);
    }
}
#else
extern "C" __global__ void pom_mine_v4_tc_sidecar_lut_seeded(
    const unsigned long long*, const unsigned long long*, unsigned int, unsigned int,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long,
    const unsigned int*, const unsigned short*, unsigned int,
    const unsigned long long*, unsigned int, unsigned long long*) {}
#endif

// ============================================================================
// PoM v4 sidecar-address tensor-core consumer (pom_mine_v4_tc_sidecar_addr_seeded).
//
// ncu on a CMP 170HX (GA100, sm_80, 64 GB HBM2e, Kimi-48B blob = 29M tiles over 610 segments):
// the LUT consumer is NOT memory bound (DRAM 35%) but integer-ALU bound (ALU pipe 84%, issue 73%).
// ~50 of the ~400 warp instructions per step resolve the tile's segment: offsets[] -> lut[] ->
// prefix[] walk -> prefix[]/bases[] -> pointer math, a 4-deep dependent load chain per lane.
// Spending ~n_tiles*8 B of otherwise idle VRAM on a per-tile device address removes all of it:
// offsets[] -> tile_addrs[off] -> cp.async. A tile that straddles a segment boundary (a handful
// per model) cannot be addressed by one base pointer; its entry is flagged with bit 0 (real
// addresses are >= 32-byte aligned) and that warp takes the established per-lane LUT path, so the
// fetched bytes are identical by construction. Fewer live registers and less shared memory per
// warp also make a 2-deep cp.async pipeline the better trade on sm_80 (+2.5-3% measured alone).
// ============================================================================

#ifndef V4_TCA_PIPE
#define V4_TCA_PIPE 2    // cp.async tile buffers per warp for the address consumer
#endif
#define V4_TILE_ADDR_STRADDLE 1ULL

// One entry per complete tile: the device address of its chunk 0 when all 32 chunks lie in one
// segment, else V4_TILE_ADDR_STRADDLE. Built once per model/prefix layout, like the snippet folds.
extern "C" __global__ void pom_build_v4_tile_addrs_lut(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, const unsigned short* lut, unsigned int lut_sh,
    unsigned long long* tile_addrs) {
    const unsigned long long i = blockIdx.x * (unsigned long long)blockDim.x + threadIdx.x;
    if (i >= n_tiles) return;
    const unsigned long long idx = i * (unsigned long long)V4_TILE_CHUNKS;
    unsigned int lo = __ldg(&lut[idx >> lut_sh]);
    while (lo + 1 < T && __ldg(&prefix[lo + 1]) <= idx) lo++;
    const unsigned long long last = idx + (V4_TILE_CHUNKS - 1);
    const bool whole = (lo + 1 >= T) || (last < __ldg(&prefix[lo + 1]));
    const unsigned long long addr = bases[lo] + (idx - prefix[lo]) * 32ULL;
    tile_addrs[i] = (whole && (addr & 31ULL) == 0ULL) ? addr : V4_TILE_ADDR_STRADDLE;
}

#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void v4_tile_cp_async_addr(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    const unsigned short* lut, unsigned int lut_sh, const unsigned long long* tile_addrs,
    unsigned int tile_index, unsigned int* s_tile, unsigned int lane) {
    const unsigned long long a = tile_addrs[tile_index];
    ulonglong2* dst = (ulonglong2*)(s_tile + lane * 8);
    if (a & V4_TILE_ADDR_STRADDLE) {   // warp-uniform: every lane read the same entry
        v4_sidecar_tile_cp_async_lut(bases, prefix, T, lut, lut_sh, tile_index, s_tile, lane);
    } else {
        const ulonglong2* q = (const ulonglong2*)a + lane * 2u;
        v4_cp_async16(dst, q);
        v4_cp_async16(dst + 1, q + 1);
    }
}

extern "C" __global__ void pom_mine_v4_tc_sidecar_addr_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned int* offsets, const unsigned short* lut, unsigned int lut_sh,
    const unsigned long long* tile_addrs,
    const unsigned long long* h10_seeds, unsigned int h10, unsigned long long* winner) {
    extern __shared__ unsigned int s_shared[];
    const unsigned int w = threadIdx.x >> 5;
    const unsigned long long i = (unsigned long long)blockIdx.x * V4_TC_WARPS + w;
    if (i >= n_nonces) return;
    const unsigned int x = threadIdx.x & 31u;
    unsigned int* s_buf = s_shared + w * (256u * (V4_TCA_PIPE + 1));
    unsigned int* s_state = s_buf + 256u * V4_TCA_PIPE;
    const unsigned long long nonce = nonce_base + i;
    unsigned long long seed = (x == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, i, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);

    #pragma unroll
    for (unsigned int p = 0; p < V4_TCA_PIPE - 1; p++) {
        if (p < K) {
            const unsigned int off = offsets[(unsigned long long)p * n_nonces + i];
            v4_tile_cp_async_addr(bases, prefix, T, lut, lut_sh, tile_addrs, off, s_buf + p * 256u, x);
        }
        asm volatile("cp.async.commit_group;");
    }
    { unsigned long long h = mix64(seed ^ (V4_S0_ROW_SALT + (unsigned long long)x));
      #pragma unroll
      for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); s_state[x * 8u + k4] = (unsigned int)h; } }
    __syncwarp();

    for (unsigned int step = 1; step <= K; step++) {
        unsigned int* cur = s_buf + ((step - 1u) % V4_TCA_PIPE) * 256u;
        asm volatile("cp.async.wait_group %0;" :: "n"(V4_TCA_PIPE - 2));
        __syncwarp();
        if (step + V4_TCA_PIPE - 2 < K) {
            const unsigned int off = offsets[
                (unsigned long long)(step + V4_TCA_PIPE - 2) * n_nonces + i];
            v4_tile_cp_async_addr(bases, prefix, T, lut, lut_sh, tile_addrs, off,
                                  s_buf + ((step + V4_TCA_PIPE - 2u) % V4_TCA_PIPE) * 256u, x);
        }
        asm volatile("cp.async.commit_group;");
        v4_imma_step(s_state, cur, step, x);
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();

    unsigned int row4[V4_D4];
    #pragma unroll
    for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = s_state[x * 8u + k4];
    unsigned int* s_tile = s_buf;
    b3_hash_row32(row4, s_tile + x * 8);
    __syncwarp();
    unsigned int* src = s_tile; unsigned int* dst = s_tile + V4_D * 8;
    for (unsigned int n = V4_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncwarp();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    if (x == 0) {
        const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
        unsigned long long pv[4];
        pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i);
    }
}
#else
extern "C" __global__ void pom_mine_v4_tc_sidecar_addr_seeded(
    const unsigned long long*, const unsigned long long*, unsigned int, unsigned int,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long,
    const unsigned int*, const unsigned short*, unsigned int, const unsigned long long*,
    const unsigned long long*, unsigned int, unsigned long long*) {}
#endif

// ============================================================================
// PoM v4 chaseless tensor-core solver (pom_mine_v4_ncf).
//
// The chase kernel re-reads every tile's snippet (32 B) that the walk fetches
// anyway, spends ~7-9% of each batch as pure serial time, and needs a
// batch*K*4B offsets buffer. This solver removes all three: one warp per
// nonce derives the NEXT tile offset from the snippet of the tile it just
// loaded (the offset chain depends only on snippets, never on the walk
// state), so the whole batch is ONE kernel with zero duplicate traffic.
// Fetch depth is 1 tile per warp by construction (off_{t+1} needs snippet_t);
// aggregate memory parallelism comes from warp count, which measures at the
// same DRAM ceiling as the pipelined chase+walk (91.5% of peak on a 5090,
// ncu) — minus the chase, net +7-8% (and much more at small batches, where
// the chase's fixed cost bites hardest: +24% at batch 8192 on a 5090).
//
// The two serial costs on the fetch-issue path are cut so the issue bubble
// does not eat the win:
//   - `% n_tiles` -> Barrett reciprocal (`inv_n` = floor(2^64-1 / n_tiles)),
//   - the per-chunk binary search over T segments -> a bucket LUT
//     (`lut[idx >> lut_sh]` = segment hint, then a short forward walk). The
//     LUT is host-built from the same prefix table the search uses, so the
//     resolved segment is identical by construction.
// Byte-exact vs pom_mine_v4 / pom_mine_v4_tc / the host walk (fins-level
// A/B over 16K nonces + the v4_walk_kind_and_exactness bracket test).
// ============================================================================

#ifndef V4_NCF_WARPS
#define V4_NCF_WARPS 4    // nonces (warps) per block; host launch must agree
#endif

__device__ __forceinline__ unsigned long long v4_barrett_mod(
    unsigned long long x, unsigned long long n, unsigned long long inv_n) {
    unsigned long long q = __umul64hi(x, inv_n);
    unsigned long long r = x - q * n;
    if (r >= n) r -= n; // floor((2^64-1)/n) underestimates the quotient by at most one
    return r;
}

__device__ __forceinline__ const ulonglong2* v4_chunk_addr_lut(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    const unsigned short* lut, unsigned int lut_sh,
    unsigned long long tile_index, unsigned int lane) {
    const unsigned long long idx = tile_index * (unsigned long long)V4_TILE_CHUNKS + lane;
    unsigned int lo = __ldg(&lut[idx >> lut_sh]);
    while (lo + 1 < T && __ldg(&prefix[lo + 1]) <= idx) lo++;
    const ulonglong2* q = (const ulonglong2*)bases[lo];
    return q + (idx - prefix[lo]) * 2ULL;
}

#if __CUDA_ARCH__ >= 800

extern "C" __global__ void pom_mine_v4_ncf_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned short* lut, unsigned int lut_sh, unsigned long long inv_n,
    const unsigned long long* h10_seeds, unsigned int h10, unsigned long long* winner,
    unsigned long long n_pad, unsigned long long inv_p, unsigned int k_pad) {
    // PoM v5 (H15): k_pad != 0 => the offset folds the walk state and routes k_pad of the K steps to
    // the context pad, addressed as tiles [n_tiles, n_tiles+n_pad) through the SAME lut/prefix (the
    // host appends the pad as one extra gather segment and rebuilds the LUT over it). inv_p =
    // Barrett reciprocal of n_pad. k_pad == 0 keeps the byte-exact v4 walk. State-carrying by
    // construction (s_state), so this fast chaseless kernel stays the v5 production path.
    extern __shared__ unsigned int s_shared[];
    const unsigned int w = threadIdx.x >> 5;
    const unsigned int x = threadIdx.x & 31u;
    const unsigned long long i = (unsigned long long)blockIdx.x * V4_NCF_WARPS + w;
    if (i >= n_nonces) return;
    // per-warp smem: [state 1 KB][2 alternating tile buffers 2 KB]
    unsigned int* s_warp = s_shared + w * (3u * 256u);
    unsigned int* s_state = s_warp;
    unsigned int* s_tiles = s_warp + 256u;

    const unsigned long long nonce = nonce_base + i;
    // Select/load the already-produced H10 seed on lane 0 and broadcast; pre-H10 retains the cheap
    // reversible fold on lane 0. Every lane then starts from the identical consensus seed.
    unsigned long long seed = ((threadIdx.x & 31u) == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, i, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);
    unsigned long long off = v4_barrett_mod(mix64(seed ^ V4_OFFSET_FIRST_SALT), n_tiles, inv_n);
    // Issue the first dependent tile before generating S_0, hiding part of its cold latency.
    {
        const ulonglong2* q = v4_chunk_addr_lut(bases, prefix, T, lut, lut_sh, off, x);
        ulonglong2* dst = (ulonglong2*)(s_tiles + 256u + x * 8);   // tile 1 -> buffer (1&1)=1
        v4_cp_async16(dst, q); v4_cp_async16(dst + 1, q + 1);
        asm volatile("cp.async.commit_group;");
    }
    { unsigned long long h = mix64(seed ^ (V4_S0_ROW_SALT + (unsigned long long)x));
      #pragma unroll
      for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); s_state[x * 8u + k4] = (unsigned int)h; } }
    __syncwarp();

    for (unsigned int step = 1; step <= K; step++) {
        unsigned int* cur = s_tiles + (step & 1u) * 256u;
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();
        if (step < K) {
            unsigned long long sf = 0;
            #pragma unroll
            for (int wd = 0; wd < 8; wd++) sf = mix64(sf ^ (unsigned long long)cur[wd]);
            // PoM v5: fold S_{step-1} (first two words of every lane's row, warp-reduced) into the
            // offset and route pad steps into the pad range. s_state still holds S_{step-1} here —
            // v4_imma_step(step) runs below — matching pom_v5::v5_next_offset exactly.
            const unsigned long long hs = k_pad != 0u ? v5_state_fold(s_state[x * 8u], s_state[x * 8u + 1u], x) : 0ULL;
            const unsigned long long raw = mix64(seed ^ (unsigned long long)(step + 1) * V4_OFFSET_STEP_SALT ^ sf ^ hs);
            off = v5_is_pad_step(step + 1u, K, k_pad)
                ? n_tiles + v4_barrett_mod(raw, n_pad, inv_p)
                : v4_barrett_mod(raw, n_tiles, inv_n);
            const ulonglong2* q = v4_chunk_addr_lut(bases, prefix, T, lut, lut_sh, off, x);
            ulonglong2* dst = (ulonglong2*)(s_tiles + ((step + 1u) & 1u) * 256u + x * 8);
            v4_cp_async16(dst, q); v4_cp_async16(dst + 1, q + 1);
        }
        asm volatile("cp.async.commit_group;");
        v4_imma_step(s_state, cur, step, x);
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();

    // root_K + fold, verbatim reference tail.
    unsigned int row4[V4_D4];
    #pragma unroll
    for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = s_state[x * 8u + k4];
    unsigned int* s_tile = s_tiles;
    b3_hash_row32(row4, s_tile + x * 8);
    __syncwarp();
    unsigned int* src = s_tile; unsigned int* dst = s_tile + V4_D * 8;
    for (unsigned int n = V4_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncwarp();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    if (x == 0) {
        const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
        unsigned long long pv[4];
        pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i);
    }
}

#else   // __CUDA_ARCH__ < 800: stub so the module still loads on old archs.
extern "C" __global__ void pom_mine_v4_ncf_seeded(
    const unsigned long long*, const unsigned long long*, unsigned int,
    unsigned long long, unsigned int,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long,
    const unsigned short*, unsigned int, unsigned long long,
    const unsigned long long*, unsigned int, unsigned long long*,
    unsigned long long, unsigned long long, unsigned int) {}
#endif

// H15/H16 state-carrying walk. Keep the established ncf entry point unchanged so
// unqualified architectures and the explicit fallback retain their original SASS.
// XOR is associative over the independent halves; SM80+ warp reductions replace
// ten 32-bit shuffle operations without changing any state bit or memory barrier.
#if __CUDA_ARCH__ >= 800
// Cache H15/H16 tile loads on SM80/86, measured on CMP 170HX and RTX 3070.
// Other architectures retain the established copy and shared-memory policy.
__device__ __forceinline__ void v5_fast_cp_async16(void* dst, const void* src) {
#if __CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 860
    unsigned long long sm = __cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;" :: "l"(sm), "l"(src));
#else
    v4_cp_async16(dst, src);
#endif
}

__device__ __forceinline__ unsigned long long v5_fast_state_fold(
    unsigned int w0, unsigned int w1, unsigned int lane) {
    const unsigned long long h = mix64((((unsigned long long)w1 << 32) | w0) ^ (unsigned long long)lane);
    const unsigned int lo = __reduce_xor_sync(0xffffffffu, (unsigned int)h);
    const unsigned int hi = __reduce_xor_sync(0xffffffffu, (unsigned int)(h >> 32));
    return ((unsigned long long)hi << 32) | lo;
}

__device__ __forceinline__ bool v5_fast_is_pad_step(
    unsigned int step, unsigned int K, unsigned int k_pad) {
    // Consensus uses 256 steps. Keep the generic division for a different K.
    return K == 256u
        ? ((step * k_pad) >> 8) != (((step - 1u) * k_pad) >> 8)
        : v5_is_pad_step(step, K, k_pad);
}

extern "C" __global__ void pom_mine_v5_ncf_fast_seeded(
    const unsigned long long* bases, const unsigned long long* prefix, unsigned int T,
    unsigned long long n_tiles, unsigned int K,
    unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long s0, unsigned long long s1, unsigned long long s2, unsigned long long s3,
    unsigned long long time_,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long nonce_base, unsigned long long n_nonces,
    const unsigned short* lut, unsigned int lut_sh, unsigned long long inv_n,
    const unsigned long long* h10_seeds, unsigned int h10, unsigned long long* winner,
    unsigned long long n_pad, unsigned long long inv_p, unsigned int k_pad) {
    // PoM v5 (H15): k_pad != 0 => the offset folds the walk state and routes k_pad of the K steps to
    // the context pad, addressed as tiles [n_tiles, n_tiles+n_pad) through the SAME lut/prefix (the
    // host appends the pad as one extra gather segment and rebuilds the LUT over it). inv_p =
    // Barrett reciprocal of n_pad. k_pad == 0 keeps the byte-exact v4 walk. State-carrying by
    // construction (s_state), so this fast chaseless kernel stays the v5 production path.
    extern __shared__ unsigned int s_shared[];
    const unsigned int w = threadIdx.x >> 5;
    const unsigned int x = threadIdx.x & 31u;
    const unsigned long long i = (unsigned long long)blockIdx.x * V4_NCF_WARPS + w;
    if (i >= n_nonces) return;
    // per-warp smem: [state 1 KB][2 alternating tile buffers 2 KB]
    unsigned int* s_warp = s_shared + w * (3u * 256u);
    unsigned int* s_state = s_warp;
    unsigned int* s_tiles = s_warp + 256u;

    const unsigned long long nonce = nonce_base + i;
    // Select/load the already-produced H10 seed on lane 0 and broadcast; pre-H10 retains the cheap
    // reversible fold on lane 0. Every lane then starts from the identical consensus seed.
    unsigned long long seed = ((threadIdx.x & 31u) == 0u)
        ? pom_seed_fold_era(h10, h10_seeds, i, nonce, time_, s0, s1, s2, s3) : 0ULL;
    seed = __shfl_sync(0xFFFFFFFFu, seed, 0);
    unsigned long long off = v4_barrett_mod(mix64(seed ^ V4_OFFSET_FIRST_SALT), n_tiles, inv_n);
    // Issue the first dependent tile before generating S_0, hiding part of its cold latency.
    {
        const ulonglong2* q = v4_chunk_addr_lut(bases, prefix, T, lut, lut_sh, off, x);
        ulonglong2* dst = (ulonglong2*)(s_tiles + 256u + x * 8);   // tile 1 -> buffer (1&1)=1
        v5_fast_cp_async16(dst, q); v5_fast_cp_async16(dst + 1, q + 1);
        asm volatile("cp.async.commit_group;");
    }
    { unsigned long long h = mix64(seed ^ (V4_S0_ROW_SALT + (unsigned long long)x));
      #pragma unroll
      for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); s_state[x * 8u + k4] = (unsigned int)h; } }
    __syncwarp();

    for (unsigned int step = 1; step <= K; step++) {
        unsigned int* cur = s_tiles + (step & 1u) * 256u;
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();
        if (step < K) {
            unsigned long long sf = 0;
            #pragma unroll
            for (int wd = 0; wd < 8; wd++) sf = mix64(sf ^ (unsigned long long)cur[wd]);
            // PoM v5: fold S_{step-1} (first two words of every lane's row, warp-reduced) into the
            // offset and route pad steps into the pad range. s_state still holds S_{step-1} here —
            // v4_imma_step(step) runs below — matching pom_v5::v5_next_offset exactly.
            const unsigned long long hs = k_pad != 0u ? v5_fast_state_fold(s_state[x * 8u], s_state[x * 8u + 1u], x) : 0ULL;
            const unsigned long long raw = mix64(seed ^ (unsigned long long)(step + 1) * V4_OFFSET_STEP_SALT ^ sf ^ hs);
            off = v5_fast_is_pad_step(step + 1u, K, k_pad)
                ? n_tiles + v4_barrett_mod(raw, n_pad, inv_p)
                : v4_barrett_mod(raw, n_tiles, inv_n);
            const ulonglong2* q = v4_chunk_addr_lut(bases, prefix, T, lut, lut_sh, off, x);
            ulonglong2* dst = (ulonglong2*)(s_tiles + ((step + 1u) & 1u) * 256u + x * 8);
            v5_fast_cp_async16(dst, q); v5_fast_cp_async16(dst + 1, q + 1);
        }
        asm volatile("cp.async.commit_group;");
        v4_imma_step(s_state, cur, step, x);
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();

    // root_K + fold, verbatim reference tail.
    unsigned int row4[V4_D4];
    #pragma unroll
    for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = s_state[x * 8u + k4];
    unsigned int* s_tile = s_tiles;
    b3_hash_row32(row4, s_tile + x * 8);
    __syncwarp();
    unsigned int* src = s_tile; unsigned int* dst = s_tile + V4_D * 8;
    for (unsigned int n = V4_D; n > 1; n >>= 1) {
        if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
        __syncwarp();
        unsigned int* tmp = src; src = dst; dst = tmp;
    }
    if (x == 0) {
        const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
        unsigned long long pv[4];
        pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i);
    }
}

#else
extern "C" __global__ void pom_mine_v5_ncf_fast_seeded(
    const unsigned long long*, const unsigned long long*, unsigned int,
    unsigned long long, unsigned int,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long,
    const unsigned short*, unsigned int, unsigned long long,
    const unsigned long long*, unsigned int, unsigned long long*,
    unsigned long long, unsigned long long, unsigned int) {}
#endif

// ============================================================================================
// PoM v5 lock-step walk over a CONTIGUOUS weight blob (H15/H16, sm_80+).
// Four nonces per 32-thread block advance step by step together:
//  - lane group g (8 lanes) derives nonce g's next offset; the serial snippet fold is computed once
//    per nonce instead of on all 32 lanes, the four groups run it side by side;
//  - every tile fetch is a coalesced 1 KiB cp.async (lane x copies bytes 16x and 512+16x) into a
//    shared layout whose 16-byte column halves are XOR-swizzled by column bit 2, and the state uses
//    the same swizzle, so the tensor-core fragment loads are bank-conflict free;
//  - weight tile t is at wbase + t * 1 KiB (canonical chunks back to back), pad tile p at
//    pbase + p * 1 KiB: no segment lookup sits on the dependent chain.
// Byte-exact with pom_mine_v5_ncf_fast_seeded (same state transition, offsets, root and pow fold).
// Shared memory: 3 KiB per nonce (state 1 KiB + two tile buffers), 12 KiB per block.
// Requires the H10+ seed array (`h10_seeds`, one seed per nonce of the batch).
// ============================================================================================
#if __CUDA_ARCH__ >= 800
#define V5LS_L 4
__device__ __forceinline__ unsigned int v5ls_sw(unsigned int r, unsigned int w) { return r * 8u + (w ^ (((r >> 2) & 1u) * 4u)); }

__device__ __forceinline__ void v5ls_load(unsigned int* tile_dst, const unsigned char* tile_src, unsigned int x) {
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const unsigned int p = x + 32u * k, col = p >> 1, half = p & 1u;
        const unsigned int word = col * 8u + ((half ^ ((col >> 2) & 1u)) * 4u);
        const unsigned long long sd = __cvta_generic_to_shared(tile_dst + word);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sd), "l"(tile_src + p * 16u));
    }
}

__device__ __forceinline__ void v5ls_step(unsigned int* s_state, const unsigned int* s_tile, unsigned int step, unsigned int x) {
    const unsigned int gid = x >> 2, tig = x & 3u;
    unsigned int a[2][4];
    #pragma unroll
    for (unsigned int g = 0; g < 2; g++) {
        const unsigned int r0 = g * 16u + gid, r1 = r0 + 8u;
        a[g][0] = s_state[v5ls_sw(r0, tig)];      a[g][1] = s_state[v5ls_sw(r1, tig)];
        a[g][2] = s_state[v5ls_sw(r0, tig + 4u)]; a[g][3] = s_state[v5ls_sw(r1, tig + 4u)];
    }
    __syncwarp();
    unsigned short* s16 = (unsigned short*)s_state;
    const unsigned int step_base = step * 0x9E3779B9u;
    #pragma unroll
    for (unsigned int cg = 0; cg < 4; cg++) {
        const unsigned int col = cg * 8u + gid;
        const unsigned int b0 = s_tile[v5ls_sw(col, tig)];
        const unsigned int b1 = s_tile[v5ls_sw(col, tig + 4u)];
        #pragma unroll
        for (unsigned int g = 0; g < 2; g++) {
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a[g][0]), "r"(a[g][1]), "r"(a[g][2]), "r"(a[g][3]), "r"(b0), "r"(b1));
            const unsigned int r0 = g * 16u + gid, r1 = r0 + 8u;
            const unsigned int j0 = cg * 8u + tig * 2u;
            const unsigned int tw0 = step_base + r0 * 0xC2B2AE35u + j0 * 0x85EBCA6Bu;
            const unsigned int tw1 = step_base + r1 * 0xC2B2AE35u + j0 * 0x85EBCA6Bu;
            s16[2u * v5ls_sw(r0, j0 >> 2) + (tig & 1u)] = (unsigned short)(v3_rho8(c0, tw0) | (v3_rho8(c1, tw0 + 0x85EBCA6Bu) << 8));
            s16[2u * v5ls_sw(r1, j0 >> 2) + (tig & 1u)] = (unsigned short)(v3_rho8(c2, tw1) | (v3_rho8(c3, tw1 + 0x85EBCA6Bu) << 8));
        }
    }
    __syncwarp();
}

template <int NL>
__device__ __forceinline__ void v5ls_walk(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    extern __shared__ unsigned int s_shared[];
    constexpr unsigned int GS = 32u / NL;
    const unsigned int x = threadIdx.x & 31u, g = x / GS;
    const unsigned long long i0 = (unsigned long long)blockIdx.x * NL;
    if (i0 >= n_nonces) return;
    const unsigned long long my_i = min(i0 + g, n_nonces - 1);
    const unsigned long long my_seed = h10_seeds[my_i];
    unsigned long long my_off = v4_barrett_mod(mix64(my_seed ^ V4_OFFSET_FIRST_SALT), n_tiles, inv_n);
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        const unsigned long long off = __shfl_sync(0xffffffffu, my_off, l * GS);
        v5ls_load(s_shared + l * 768u + 512u, wbase + off * 1024ULL, x);       // tile 1 -> buffer 1
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        unsigned int* st = s_shared + l * 768u;
        const unsigned long long sd = __shfl_sync(0xffffffffu, my_seed, l * GS);
        unsigned long long h = mix64(sd ^ (V4_S0_ROW_SALT + (unsigned long long)x));
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); st[v5ls_sw(x, k4)] = (unsigned int)h; }
    }
    __syncwarp();
    for (unsigned int step = 1; step <= K; step++) {
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();
        const unsigned int cb = (step & 1u) * 256u;
        if (step < K) {
            // S_{step-1} state folds of all four nonces (row x on lane x, warp-reduced).
            unsigned long long hs_mine = 0;
            const unsigned int f0 = v5ls_sw(x, 0);
            #pragma unroll
            for (int l = 0; l < NL; l++) {
                const unsigned int* st = s_shared + l * 768u;
                const unsigned long long hs = v5_fast_state_fold(st[f0], st[f0 + 1u], x);
                if (g == (unsigned)l) hs_mine = hs;
            }
            const unsigned int* cur = s_shared + g * 768u + 256u + cb;   // column 0 is never swizzled
            unsigned long long sf = 0;
            #pragma unroll
            for (int wd = 0; wd < 8; wd++) sf = mix64(sf ^ (unsigned long long)cur[wd]);
            const unsigned long long raw = mix64(my_seed ^ (unsigned long long)(step + 1) * V4_OFFSET_STEP_SALT ^ sf ^ hs_mine);
            const bool pad = v5_fast_is_pad_step(step + 1u, K, k_pad);
            my_off = pad ? n_tiles + v4_barrett_mod(raw, n_pad, inv_p) : v4_barrett_mod(raw, n_tiles, inv_n);
            #pragma unroll
            for (int l = 0; l < NL; l++) {
                const unsigned long long off = __shfl_sync(0xffffffffu, my_off, l * GS);
                const unsigned char* src = off < n_tiles ? wbase + off * 1024ULL : pbase + (off - n_tiles) * 1024ULL;
                v5ls_load(s_shared + l * 768u + 256u + (cb ^ 256u), src, x);
            }
        }
        asm volatile("cp.async.commit_group;");
        #pragma unroll
        for (int l = 0; l < NL; l++) v5ls_step(s_shared + l * 768u, s_shared + l * 768u + 256u + cb, step, x);
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        unsigned int* st = s_shared + l * 768u;
        unsigned int row4[V4_D4];
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = st[v5ls_sw(x, k4)];
        unsigned int* s_tile = st + 256u;               // both tile buffers are free now
        b3_hash_row32(row4, s_tile + x * 8);
        __syncwarp();
        unsigned int* src = s_tile; unsigned int* dst = s_tile + V4_D * 8;
        for (unsigned int n = V4_D; n > 1; n >>= 1) {
            if (x < n / 2) b3_hash_pair(src + x * 16, dst + x * 8);
            __syncwarp();
            unsigned int* tmp = src; src = dst; dst = tmp;
        }
        if (x == 0 && i0 + l < n_nonces) {
            const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
            unsigned long long pv[4];
            pom_pow_fold(fin, p0, p1, p2, p3, pv);
            if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i0 + l);
        }
        __syncwarp();
    }
}

// Four nonces per 32-thread block (best measured on RTX 5090).
extern "C" __global__ void __launch_bounds__(32) pom_mine_v5_lockstep_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk<4>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
// Two nonces per 32-thread block (best measured on RTX 3070 / RTX 5080); 6 KiB shared memory.
extern "C" __global__ void __launch_bounds__(32) pom_mine_v5_lockstep2_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk<2>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
// Optional one-tile pipeline: stage all A/B fragments before reusing the tile buffer.
// 2 KiB per nonce; the freed state storage holds Merkle parents after leaf hashing.
__device__ __forceinline__ void v5ls_load_one(unsigned int* tile_dst, const unsigned char* tile_src, unsigned int x) {
    #pragma unroll
    for (int k = 0; k < 2; k++) {
        const unsigned int p = x + 32u * k, col = p >> 1, half = p & 1u;
        const unsigned int word = col * 8u + ((half ^ ((col >> 2) & 1u)) * 4u);
        const unsigned long long sd = __cvta_generic_to_shared(tile_dst + word);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "l"(sd), "l"(tile_src + p * 16u) : "memory");
    }
}

__device__ __forceinline__ void v5ls_step_one(unsigned int* s_state, const unsigned int* s_tile, unsigned int step, unsigned int x, const unsigned char* next_src, bool has_next) {
    const unsigned int gid = x >> 2, tig = x & 3u;
    unsigned int a[2][4];
    #pragma unroll
    for (unsigned int g = 0; g < 2; g++) {
        const unsigned int r0 = g * 16u + gid, r1 = r0 + 8u;
        a[g][0] = s_state[v5ls_sw(r0, tig)];      a[g][1] = s_state[v5ls_sw(r1, tig)];
        a[g][2] = s_state[v5ls_sw(r0, tig + 4u)]; a[g][3] = s_state[v5ls_sw(r1, tig + 4u)];
    }
    unsigned int bs[4][2];
    #pragma unroll
    for(unsigned int cg=0;cg<4;cg++) {
        const unsigned int col=cg*8u+gid;
        bs[cg][0]=s_tile[v5ls_sw(col,tig)];
        bs[cg][1]=s_tile[v5ls_sw(col,tig+4u)];
    }
    __syncwarp();
    asm volatile("" ::: "memory");
    if(has_next) v5ls_load_one(s_state+256u,next_src,x);
    unsigned short* s16 = (unsigned short*)s_state;
    const unsigned int step_base = step * 0x9E3779B9u;
    #pragma unroll
    for (unsigned int cg = 0; cg < 4; cg++) {
        const unsigned int col = cg * 8u + gid;
        const unsigned int b0 = bs[cg][0];
        const unsigned int b1 = bs[cg][1];
        #pragma unroll
        for (unsigned int g = 0; g < 2; g++) {
            int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                : "r"(a[g][0]), "r"(a[g][1]), "r"(a[g][2]), "r"(a[g][3]), "r"(b0), "r"(b1));
            const unsigned int r0 = g * 16u + gid, r1 = r0 + 8u;
            const unsigned int j0 = cg * 8u + tig * 2u;
            const unsigned int tw0 = step_base + r0 * 0xC2B2AE35u + j0 * 0x85EBCA6Bu;
            const unsigned int tw1 = step_base + r1 * 0xC2B2AE35u + j0 * 0x85EBCA6Bu;
            s16[2u * v5ls_sw(r0, j0 >> 2) + (tig & 1u)] = (unsigned short)(v3_rho8(c0, tw0) | (v3_rho8(c1, tw0 + 0x85EBCA6Bu) << 8));
            s16[2u * v5ls_sw(r1, j0 >> 2) + (tig & 1u)] = (unsigned short)(v3_rho8(c2, tw1) | (v3_rho8(c3, tw1 + 0x85EBCA6Bu) << 8));
        }
    }
    __syncwarp();
}

template <int NL>
__device__ __forceinline__ void v5ls_walk_one(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    extern __shared__ unsigned int s_shared[];
    constexpr unsigned int GS = 32u / NL;
    const unsigned int x = threadIdx.x & 31u, g = x / GS;
    const unsigned long long i0 = (unsigned long long)blockIdx.x * NL;
    if (i0 >= n_nonces) return;
    const unsigned long long my_i = min(i0 + g, n_nonces - 1);
    const unsigned long long my_seed = h10_seeds[my_i];
    unsigned long long my_off = v4_barrett_mod(mix64(my_seed ^ V4_OFFSET_FIRST_SALT), n_tiles, inv_n);
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        const unsigned long long off = __shfl_sync(0xffffffffu, my_off, l * GS);
        v5ls_load_one(s_shared + l * 512u + 256u, wbase + off * 1024ULL, x);       // tile 1 -> buffer 1
    }
    asm volatile("cp.async.commit_group;");
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        unsigned int* st = s_shared + l * 512u;
        const unsigned long long sd = __shfl_sync(0xffffffffu, my_seed, l * GS);
        unsigned long long h = mix64(sd ^ (V4_S0_ROW_SALT + (unsigned long long)x));
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) { h = mix64(h); st[v5ls_sw(x, k4)] = (unsigned int)h; }
    }
    __syncwarp();
    for (unsigned int step = 1; step <= K; step++) {
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();
        const unsigned int cb = 0;
        if (step < K) {
            // S_{step-1} state folds of all nonces (row x on lane x, warp-reduced).
            unsigned long long hs_mine = 0;
            const unsigned int f0 = v5ls_sw(x, 0);
            #pragma unroll
            for (int l = 0; l < NL; l++) {
                const unsigned int* st = s_shared + l * 512u;
                const unsigned long long hs = v5_fast_state_fold(st[f0], st[f0 + 1u], x);
                if (g == (unsigned)l) hs_mine = hs;
            }
            const unsigned int* cur = s_shared + g * 512u + 256u + cb;   // column 0 is never swizzled
            unsigned long long sf = 0;
            #pragma unroll
            for (int wd = 0; wd < 8; wd++) sf = mix64(sf ^ (unsigned long long)cur[wd]);
            const unsigned long long raw = mix64(my_seed ^ (unsigned long long)(step + 1) * V4_OFFSET_STEP_SALT ^ sf ^ hs_mine);
            const bool pad = v5_fast_is_pad_step(step + 1u, K, k_pad);
            my_off = pad ? n_tiles + v4_barrett_mod(raw, n_pad, inv_p) : v4_barrett_mod(raw, n_tiles, inv_n);
        }
        #pragma unroll
        for (int l=0;l<NL;l++) {
            const unsigned long long off=__shfl_sync(0xffffffffu,my_off,l*GS);
            const unsigned char* next_src=off<n_tiles?wbase+off*1024ULL:pbase+(off-n_tiles)*1024ULL;
            v5ls_step_one(s_shared+l*512u,s_shared+l*512u+256u,step,x,next_src,step<K);
        }
        asm volatile("cp.async.commit_group;");
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();
    // Keep all nonces' trees live together; pack independent parents into one warp.
    #pragma unroll
    for (int l=0;l<NL;l++) {
        unsigned int* st=s_shared+l*512u;
        unsigned int row4[V4_D4];
        #pragma unroll
        for(int k4=0;k4<V4_D4;k4++) row4[k4]=st[v5ls_sw(x,k4)];
        b3_hash_row32(row4,st+256u+x*8u);
    }
    __syncwarp();
    unsigned int src_off=256u, dst_off=0u;
    for(unsigned int n=32u;n>1;n>>=1) {
        const unsigned int parents=n/2;
        for(unsigned int j=x;j<NL*parents;j+=32) {
            const unsigned int l=j/parents,node=j%parents;
            unsigned int* st=s_shared+l*512u;
            b3_hash_pair(st+src_off+node*16u,st+dst_off+node*8u);
        }
        __syncwarp();
        unsigned int temp=src_off;src_off=dst_off;dst_off=temp;
    }
    if(x<NL && i0+x<n_nonces) {
        unsigned int* src=s_shared+x*512u+src_off;
        const unsigned long long fin=(unsigned long long)src[0]|((unsigned long long)src[1]<<32);
        unsigned long long pv[4];pom_pow_fold(fin,p0,p1,p2,p3,pv);
        if(pom_le_leq(pv,t0,t1,t2,t3)) atomicMin(winner,i0+x);
    }
}

// Four nonces per block, 8 KiB shared memory; competes with the established layouts.
extern "C" __global__ void __launch_bounds__(32) pom_mine_v5_inplace4_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_one<4>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
// Two nonces per block, 4 KiB shared memory; selected only after per-card qualification.
extern "C" __global__ void __launch_bounds__(32) pom_mine_v5_inplace2_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_one<2>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}

// Multi-warp ldmatrix in-place lock-step walk (sm_80+).
// Precomputes per-lane smem byte offsets once outside the K-step loop, loads A and B via
// ldmatrix.x4, uses a uniform weight/pad base pointer with 32-bit tile indices (widened to u64
// before * 1024ULL; host guards n_tiles, n_pad <= u32::MAX), 1-lane-per-nonce offset chain with
// 128-bit LDS snippet loads, and overlaps state_fold(S_t) with the next step's cp.async fetch.
// Multi-warp blocks (WARPS=4) eliminate per-block smem driver reserve waste on SM80 (164 KiB
// carveout -> NL=5 x 4 warps = 40 KiB/block = 16 warps/SM balanced 4x4 across schedulers).
__device__ __forceinline__ void v5ls_st_s16(unsigned int addr, unsigned int val) {
    asm volatile("st.shared.u16 [%0], %1;" :: "r"(addr), "h"((unsigned short)val) : "memory");
}
__device__ __forceinline__ void v5ls_cp_async16(unsigned int saddr, const unsigned char* gptr) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(saddr), "l"(gptr) : "memory");
}
__device__ __forceinline__ void v5ls_ldm_x4(
    unsigned int &r0, unsigned int &r1, unsigned int &r2, unsigned int &r3, unsigned int saddr) {
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(saddr));
}

// RHO selects how the per-value scramble (v3_rho8) is evaluated; the results are identical.
//   0: as written in the spec: two multiplies, two shifts, three XORs per value.
//   1: the last stage as two products of the same value (x * C2 and x * 8*C2: the low byte of the
//      first and byte 2 of the second are the two bytes the spec XORs), so the 13-bit shift and one
//      XOR per value go; two byte selects and one XOR per PAIR of values remain.
//   2: as 1, and the 16-bit shift of the first stage is a high multiply by 2^16 (slower on GA100; kept for tests).
// On sm_80 class cards the shift / logic pipe is the busy one and the multiplier is not (GA100:
// 85 % against 36 %). The constants 2^16 and 8*C2 are formed from K (= 256, checked by the host) so
// that the compiler keeps the multiplies.
// FT = 1 takes the snippet fold of a tile from `folds` (one u64 per tile of the pad-extended map: weight
// tile t at [t], pad tile t at [n_tiles + t]) instead of hashing the tile's first 32 bytes: one small
// load per nonce and step in place of eight mix64 per warp and step. The load is issued together with
// the tile copy, so it adds nothing to the dependent chain. For cards that are bound by arithmetic.
template <int NL, int WARPS, int RHO = 0, int FT = 0>
__device__ __forceinline__ void v5ls_walk_ldsm(
    const unsigned char* __restrict__ wbase, unsigned long long n_tiles,
    const unsigned char* __restrict__ pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* __restrict__ h10_seeds, unsigned long long* __restrict__ winner,
    const unsigned long long* __restrict__ folds = nullptr) {
    extern __shared__ unsigned int s_shared[];
    const unsigned int w = threadIdx.x >> 5, x = threadIdx.x & 31u;
    const unsigned long long i0 = ((unsigned long long)blockIdx.x * (unsigned long long)WARPS + (unsigned long long)w) * (unsigned long long)NL;
    if (i0 >= n_nonces) return;

    unsigned int* s_w = s_shared + w * ((unsigned int)NL * 512u);
    const unsigned int s_w_base = (unsigned int)__cvta_generic_to_shared(s_w);

    // Precompute all constant per-lane shared-memory byte offsets once.
    const unsigned int r_ld = x & 15u, half_ld = x >> 4;
    const unsigned int off_a0 = s_w_base + v5ls_sw(r_ld, half_ld * 4u) * 4u;
    const unsigned int off_a1 = s_w_base + v5ls_sw(r_ld + 16u, half_ld * 4u) * 4u;
    const unsigned int col0 = (x & 7u) + ((x >> 4) * 8u), bh = (x >> 3) & 1u;
    const unsigned int off_b0 = s_w_base + (256u + v5ls_sw(col0, bh * 4u)) * 4u;
    const unsigned int off_b1 = s_w_base + (256u + v5ls_sw(col0 + 16u, bh * 4u)) * 4u;

    const unsigned int p_t0 = x, col_t0 = p_t0 >> 1, half_t0 = p_t0 & 1u;
    const unsigned int off_t0 = s_w_base + (256u + col_t0 * 8u + ((half_t0 ^ ((col_t0 >> 2) & 1u)) * 4u)) * 4u;
    const unsigned int p_t1 = x + 32u, col_t1 = p_t1 >> 1, half_t1 = p_t1 & 1u;
    const unsigned int off_t1 = s_w_base + (256u + col_t1 * 8u + ((half_t1 ^ ((col_t1 >> 2) & 1u)) * 4u)) * 4u;
    const unsigned int g_off0 = p_t0 * 16u, g_off1 = p_t1 * 16u;

    const unsigned int gid = x >> 2, tig = x & 3u;
    const unsigned int r0_0 = gid, r1_0 = gid + 8u, r0_1 = gid + 16u, r1_1 = gid + 24u;
    const unsigned int lo_hi = tig & 1u, w0 = tig >> 1;
    const unsigned int off_s_cg0 = s_w_base + (2u * v5ls_sw(r0_0, w0)      + lo_hi) * 2u;
    const unsigned int off_s_cg2 = s_w_base + (2u * v5ls_sw(r0_0, w0 + 4u) + lo_hi) * 2u;
    const unsigned int off_sf = s_w_base + v5ls_sw(x, 0) * 4u;
    const unsigned int off_cur = s_w_base + (x * 512u + 256u) * 4u;

    const unsigned long long my_seed = (x < (unsigned int)NL) ? h10_seeds[min(i0 + (unsigned long long)x, n_nonces - 1)] : 0ULL;
    unsigned int my_off = (x < (unsigned int)NL)
        ? (unsigned int)v4_barrett_mod(mix64(my_seed ^ V4_OFFSET_FIRST_SALT), n_tiles, inv_n)
        : 0u;
    // FT: fold of the tile that is being fetched (lane l holds it for nonce l).
    unsigned long long my_sf = 0ULL;
    if (FT != 0 && x < (unsigned int)NL) my_sf = __ldg(&folds[my_off]);

    #pragma unroll
    for (int l = 0; l < NL; l++) {
        const unsigned int off = __shfl_sync(0xffffffffu, my_off, l);
        const unsigned char* src = wbase + (unsigned long long)off * 1024ULL;
        v5ls_cp_async16(off_t0 + (unsigned int)l * 2048u, src + g_off0);
        v5ls_cp_async16(off_t1 + (unsigned int)l * 2048u, src + g_off1);
    }
    asm volatile("cp.async.commit_group;");

    unsigned long long hs_mine = 0ULL;
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        unsigned int* st = s_w + (unsigned int)l * 512u;
        const unsigned long long sd = __shfl_sync(0xffffffffu, my_seed, l);
        unsigned long long h = mix64(sd ^ (V4_S0_ROW_SALT + (unsigned long long)x));
        unsigned int row0 = 0u, row1 = 0u;
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) {
            h = mix64(h);
            const unsigned int v = (unsigned int)h;
            st[v5ls_sw(x, k4)] = v;
            if (k4 == 0) row0 = v;
            if (k4 == 1) row1 = v;
        }
        // Overlap state_fold(S_0) with tile 1's cp.async fetch.
        const unsigned long long hs = v5_fast_state_fold(row0, row1, x);
        if (x == (unsigned int)l) hs_mine = hs;
    }
    __syncwarp();

    const unsigned int inv00 = r0_0 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;
    const unsigned int inv01 = r1_0 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;
    const unsigned int inv10 = r0_1 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;
    const unsigned int inv11 = r1_1 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;
    // K is 256: 2^16 = K * K and 8 = K >> 5 (RHO != 0 only; see the comment at the template).
    const unsigned int rho_sh16 = K * K;
    const unsigned int rho_c2x8 = 0x85EBCA6Bu * (K >> 5);

    for (unsigned int step = 1u; step <= K; step++) {
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();
        const bool has_next = (step < K);
        const bool pad = has_next && v5_fast_is_pad_step(step + 1u, K, k_pad);
        const unsigned char* base_ptr = pad ? pbase : wbase;
        if (has_next && x < (unsigned int)NL) {
            unsigned long long sf;
            if (FT != 0) {
                sf = my_sf;
            } else {
                uint4 q0, q1;
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(off_cur));
                asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(off_cur + 16u));
                sf = mix64((unsigned long long)q0.x);
                sf = mix64(sf ^ (unsigned long long)q0.y); sf = mix64(sf ^ (unsigned long long)q0.z); sf = mix64(sf ^ (unsigned long long)q0.w);
                sf = mix64(sf ^ (unsigned long long)q1.x); sf = mix64(sf ^ (unsigned long long)q1.y); sf = mix64(sf ^ (unsigned long long)q1.z); sf = mix64(sf ^ (unsigned long long)q1.w);
            }
            const unsigned long long raw = mix64(my_seed ^ (unsigned long long)(step + 1u) * V4_OFFSET_STEP_SALT ^ sf ^ hs_mine);
            my_off = pad ? (unsigned int)v4_barrett_mod(raw, n_pad, inv_p) : (unsigned int)v4_barrett_mod(raw, n_tiles, inv_n);
            // The fold of the tile fetched in this step is used at the top of the next one.
            if (FT != 0) my_sf = __ldg(&folds[(pad ? n_tiles : 0ULL) + (unsigned long long)my_off]);
        }

        const unsigned int step_base = step * 0x9E3779B9u;
        const unsigned int base00 = step_base + inv00, base01 = step_base + inv01;
        const unsigned int base10 = step_base + inv10, base11 = step_base + inv11;

        #pragma unroll
        for (int l = 0; l < NL; l++) {
            const unsigned int off = __shfl_sync(0xffffffffu, my_off, l);
            const unsigned char* next_src = base_ptr + (unsigned long long)off * 1024ULL;
            const unsigned int l_off = (unsigned int)l * 2048u;

            unsigned int a[2][4], bs[4][2];
            v5ls_ldm_x4(a[0][0], a[0][1], a[0][2], a[0][3], off_a0 + l_off);
            v5ls_ldm_x4(a[1][0], a[1][1], a[1][2], a[1][3], off_a1 + l_off);
            v5ls_ldm_x4(bs[0][0], bs[0][1], bs[1][0], bs[1][1], off_b0 + l_off);
            v5ls_ldm_x4(bs[2][0], bs[2][1], bs[3][0], bs[3][1], off_b1 + l_off);
            __syncwarp();
            if (has_next) {
                v5ls_cp_async16(off_t0 + l_off, next_src + g_off0);
                v5ls_cp_async16(off_t1 + l_off, next_src + g_off1);
            }

            #pragma unroll
            for (unsigned int cg = 0; cg < 4; cg++) {
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                             : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(bs[cg][0]), "r"(bs[cg][1]));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                             : "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(bs[cg][0]), "r"(bs[cg][1]));
                const unsigned int j0 = (cg * 8u) * 0x85EBCA6Bu, j1 = j0 + 0x85EBCA6Bu;
                unsigned int z0 = (unsigned int)c0 ^ (base00 + j0), z1 = (unsigned int)c1 ^ (base00 + j1);
                unsigned int z2 = (unsigned int)c2 ^ (base01 + j0), z3 = (unsigned int)c3 ^ (base01 + j1);
                unsigned int z4 = (unsigned int)d0 ^ (base10 + j0), z5 = (unsigned int)d1 ^ (base10 + j1);
                unsigned int z6 = (unsigned int)d2 ^ (base11 + j0), z7 = (unsigned int)d3 ^ (base11 + j1);
                z0 *= 0x9E3779B9u; z1 *= 0x9E3779B9u; z2 *= 0x9E3779B9u; z3 *= 0x9E3779B9u;
                z4 *= 0x9E3779B9u; z5 *= 0x9E3779B9u; z6 *= 0x9E3779B9u; z7 *= 0x9E3779B9u;
                const unsigned int sb = ((cg < 2u) ? off_s_cg0 : off_s_cg2) + l_off + ((cg & 1u) * 8u);
                if (RHO == 0) {
                    z0 ^= z0 >> 16; z1 ^= z1 >> 16; z2 ^= z2 >> 16; z3 ^= z3 >> 16;
                    z4 ^= z4 >> 16; z5 ^= z5 >> 16; z6 ^= z6 >> 16; z7 ^= z7 >> 16;
                    z0 *= 0x85EBCA6Bu; z1 *= 0x85EBCA6Bu; z2 *= 0x85EBCA6Bu; z3 *= 0x85EBCA6Bu;
                    z4 *= 0x85EBCA6Bu; z5 *= 0x85EBCA6Bu; z6 *= 0x85EBCA6Bu; z7 *= 0x85EBCA6Bu;
                    z0 ^= z0 >> 13; z1 ^= z1 >> 13; z2 ^= z2 >> 13; z3 ^= z3 >> 13;
                    z4 ^= z4 >> 13; z5 ^= z5 >> 13; z6 ^= z6 >> 13; z7 ^= z7 >> 13;
                    v5ls_st_s16(sb,        __byte_perm(z0, z1, 0x0040u));
                    v5ls_st_s16(sb + 256u, __byte_perm(z2, z3, 0x0040u));
                    v5ls_st_s16(sb + 512u, __byte_perm(z4, z5, 0x0040u));
                    v5ls_st_s16(sb + 768u, __byte_perm(z6, z7, 0x0040u));
                } else {
                    if (RHO == 2) {
                        z0 ^= __umulhi(z0, rho_sh16); z1 ^= __umulhi(z1, rho_sh16); z2 ^= __umulhi(z2, rho_sh16); z3 ^= __umulhi(z3, rho_sh16);
                        z4 ^= __umulhi(z4, rho_sh16); z5 ^= __umulhi(z5, rho_sh16); z6 ^= __umulhi(z6, rho_sh16); z7 ^= __umulhi(z7, rho_sh16);
                    } else {
                        z0 ^= z0 >> 16; z1 ^= z1 >> 16; z2 ^= z2 >> 16; z3 ^= z3 >> 16;
                        z4 ^= z4 >> 16; z5 ^= z5 >> 16; z6 ^= z6 >> 16; z7 ^= z7 >> 16;
                    }
                    // w = z * C2: the result byte is (w & 0xff) ^ ((w >> 13) & 0xff) = byte 0 of z * C2 XOR byte 2 of z * 8*C2.
                    const unsigned int m0 = z0 * 0x85EBCA6Bu, m1 = z1 * 0x85EBCA6Bu, m2 = z2 * 0x85EBCA6Bu, m3 = z3 * 0x85EBCA6Bu;
                    const unsigned int m4 = z4 * 0x85EBCA6Bu, m5 = z5 * 0x85EBCA6Bu, m6 = z6 * 0x85EBCA6Bu, m7 = z7 * 0x85EBCA6Bu;
                    const unsigned int n0 = z0 * rho_c2x8, n1 = z1 * rho_c2x8, n2 = z2 * rho_c2x8, n3 = z3 * rho_c2x8;
                    const unsigned int n4 = z4 * rho_c2x8, n5 = z5 * rho_c2x8, n6 = z6 * rho_c2x8, n7 = z7 * rho_c2x8;
                    v5ls_st_s16(sb,        __byte_perm(m0, m1, 0x0040u) ^ __byte_perm(n0, n1, 0x0062u));
                    v5ls_st_s16(sb + 256u, __byte_perm(m2, m3, 0x0040u) ^ __byte_perm(n2, n3, 0x0062u));
                    v5ls_st_s16(sb + 512u, __byte_perm(m4, m5, 0x0040u) ^ __byte_perm(n4, n5, 0x0062u));
                    v5ls_st_s16(sb + 768u, __byte_perm(m6, m7, 0x0040u) ^ __byte_perm(n6, n7, 0x0062u));
                }
            }
            __syncwarp();
        }
        asm volatile("cp.async.commit_group;");
        if (has_next) {
            #pragma unroll
            for (int l = 0; l < NL; l++) {
                uint2 v;
                asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(off_sf + (unsigned int)l * 2048u));
                const unsigned long long hs = v5_fast_state_fold(v.x, v.y, x);
                if (x == (unsigned int)l) hs_mine = hs;
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        unsigned int* st = s_w + (unsigned int)l * 512u;
        unsigned int row4[V4_D4];
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = st[v5ls_sw(x, k4)];
        b3_hash_row32(row4, st + 256u + x * 8u);
    }
    __syncwarp();
    unsigned int src_off = 256u, dst_off = 0u;
    for (unsigned int n = 32u; n > 1; n >>= 1) {
        const unsigned int parents = n / 2;
        for (unsigned int j = x; j < (unsigned int)NL * parents; j += 32u) {
            const unsigned int l = j / parents, node = j % parents;
            unsigned int* st = s_w + l * 512u;
            b3_hash_pair(st + src_off + node * 16u, st + dst_off + node * 8u);
        }
        __syncwarp();
        unsigned int temp = src_off; src_off = dst_off; dst_off = temp;
    }
    if (x < (unsigned int)NL && i0 + (unsigned long long)x < n_nonces) {
        unsigned int* src = s_w + x * 512u + src_off;
        const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
        unsigned long long pv[4]; pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i0 + (unsigned long long)x);
    }
}

// 2 nonces/warp x 2 warps/block = 4 nonces/block, 8 KiB shared memory (sm_80+: best on 5080/5060Ti/4070TiS/3070).
extern "C" __global__ void __launch_bounds__(64) pom_mine_v5_inplace2_ldsm_w2_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<2, 2>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
// 3 nonces/warp x 4 warps/block = 12 nonces/block, 24 KiB shared memory (sm_80+: 4 blocks/SM = 16 warps/SM on 100 KiB SMEM, best on 5090/5070Ti).
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace3_ldsm_w4_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<3, 4>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
// 5 nonces/warp x 4 warps/block = 20 nonces/block, 40 KiB shared memory (sm_80+: 16 warps/SM on GA100).
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace5_ldsm_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<5, 4>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
// 6 nonces/warp x 4 warps/block = 24 nonces/block, 48 KiB shared memory.
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace6_ldsm_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<6, 4>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
// Variants of the ldsm layouts with the same results: "ms" = scramble with its last stage as two products (RHO 1),
// "msf" = ms and the snippet fold from the per-tile table (FT 1, one more argument). The host cross-checks and times
// them like every other layout and requires K == 256.
extern "C" __global__ void __launch_bounds__(64) pom_mine_v5_inplace2_ldsm_w2_ms_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<2, 2, 1, 0>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
extern "C" __global__ void __launch_bounds__(64) pom_mine_v5_inplace2_ldsm_w2_msf_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner, const unsigned long long* folds) {
    v5ls_walk_ldsm<2, 2, 1, 1>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner, folds);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace3_ldsm_w4_ms_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<3, 4, 1, 0>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace3_ldsm_w4_msf_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner, const unsigned long long* folds) {
    v5ls_walk_ldsm<3, 4, 1, 1>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner, folds);
}
// 4 nonces/warp x 4 warps/block = 16 nonces/block, 32 KiB shared memory (five blocks per SM on GA100).
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace4_ldsm_w4_ms_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<4, 4, 1, 0>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace4_ldsm_w4_msf_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner, const unsigned long long* folds) {
    v5ls_walk_ldsm<4, 4, 1, 1>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner, folds);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace5_ldsm_ms_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<5, 4, 1, 0>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace5_ldsm_msf_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner, const unsigned long long* folds) {
    v5ls_walk_ldsm<5, 4, 1, 1>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner, folds);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace6_ldsm_ms_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm<6, 4, 1, 0>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace6_ldsm_msf_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner, const unsigned long long* folds) {
    v5ls_walk_ldsm<6, 4, 1, 1>(wbase, n_tiles, pbase, n_pad, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner, folds);
}

// Host-RAM pinned PCIe prefix offload variant of v5ls_walk_ldsm (sm_80+).
// Mirrors the first `host_tiles` weight tiles into zero-copy pinned host memory (`hbase`),
// serving those random 1 KiB reads over PCIe in parallel with GDDR/HBM bandwidth.
// Uses a warp-uniform bitmask (`host_mask`) so the hot MMA loop keeps 0 spills and 79 regs,
// and overlaps the rare PCIe load with state_fold after VRAM cp.async issuance.
__device__ __forceinline__ uint4 v5ls_ld_host_v4(const unsigned char* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ void v5ls_st_smem_v4(unsigned int saddr, uint4 v) {
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "r"(saddr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

template <int NL, int WARPS>
__device__ __forceinline__ void v5ls_walk_ldsm_host(
    const unsigned char* __restrict__ wbase, unsigned long long n_tiles,
    const unsigned char* __restrict__ pbase, unsigned long long n_pad,
    const unsigned char* __restrict__ hbase, unsigned int host_tiles,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* __restrict__ h10_seeds, unsigned long long* __restrict__ winner) {
    extern __shared__ unsigned int s_shared[];
    const unsigned int w = threadIdx.x >> 5, x = threadIdx.x & 31u;
    const unsigned long long i0 = ((unsigned long long)blockIdx.x * (unsigned long long)WARPS + (unsigned long long)w) * (unsigned long long)NL;
    if (i0 >= n_nonces) return;

    unsigned int* s_w = s_shared + w * ((unsigned int)NL * 512u);
    const unsigned int s_w_base = (unsigned int)__cvta_generic_to_shared(s_w);

    const unsigned int r_ld = x & 15u, half_ld = x >> 4;
    const unsigned int off_a0 = s_w_base + v5ls_sw(r_ld, half_ld * 4u) * 4u;
    const unsigned int off_a1 = s_w_base + v5ls_sw(r_ld + 16u, half_ld * 4u) * 4u;
    const unsigned int col0 = (x & 7u) + ((x >> 4) * 8u), bh = (x >> 3) & 1u;
    const unsigned int off_b0 = s_w_base + (256u + v5ls_sw(col0, bh * 4u)) * 4u;
    const unsigned int off_b1 = s_w_base + (256u + v5ls_sw(col0 + 16u, bh * 4u)) * 4u;

    const unsigned int p_t0 = x, col_t0 = p_t0 >> 1, half_t0 = p_t0 & 1u;
    const unsigned int off_t0 = s_w_base + (256u + col_t0 * 8u + ((half_t0 ^ ((col_t0 >> 2) & 1u)) * 4u)) * 4u;
    const unsigned int p_t1 = x + 32u, col_t1 = p_t1 >> 1, half_t1 = p_t1 & 1u;
    const unsigned int off_t1 = s_w_base + (256u + col_t1 * 8u + ((half_t1 ^ ((col_t1 >> 2) & 1u)) * 4u)) * 4u;
    const unsigned int g_off0 = p_t0 * 16u, g_off1 = p_t1 * 16u;

    const unsigned int gid = x >> 2, tig = x & 3u;
    const unsigned int r0_0 = gid, r1_0 = gid + 8u, r0_1 = gid + 16u, r1_1 = gid + 24u;
    const unsigned int lo_hi = tig & 1u, w0 = tig >> 1;
    const unsigned int off_s_cg0 = s_w_base + (2u * v5ls_sw(r0_0, w0)      + lo_hi) * 2u;
    const unsigned int off_s_cg2 = s_w_base + (2u * v5ls_sw(r0_0, w0 + 4u) + lo_hi) * 2u;
    const unsigned int off_sf = s_w_base + v5ls_sw(x, 0) * 4u;
    const unsigned int off_cur = s_w_base + (x * 512u + 256u) * 4u;

    const unsigned long long my_seed = (x < (unsigned int)NL) ? h10_seeds[min(i0 + (unsigned long long)x, n_nonces - 1)] : 0ULL;
    unsigned int my_off = (x < (unsigned int)NL)
        ? (unsigned int)v4_barrett_mod(mix64(my_seed ^ V4_OFFSET_FIRST_SALT), n_tiles, inv_n)
        : 0u;

    #pragma unroll
    for (int l = 0; l < NL; l++) {
        const unsigned int off = __shfl_sync(0xffffffffu, my_off, l);
        if (off < host_tiles) {
            const unsigned char* src = hbase + (unsigned long long)off * 1024ULL;
            v5ls_st_smem_v4(off_t0 + (unsigned int)l * 2048u, v5ls_ld_host_v4(src + g_off0));
            v5ls_st_smem_v4(off_t1 + (unsigned int)l * 2048u, v5ls_ld_host_v4(src + g_off1));
        } else {
            const unsigned char* src = wbase + (unsigned long long)off * 1024ULL;
            v5ls_cp_async16(off_t0 + (unsigned int)l * 2048u, src + g_off0);
            v5ls_cp_async16(off_t1 + (unsigned int)l * 2048u, src + g_off1);
        }
    }
    asm volatile("cp.async.commit_group;");

    unsigned long long hs_mine = 0ULL;
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        unsigned int* st = s_w + (unsigned int)l * 512u;
        const unsigned long long sd = __shfl_sync(0xffffffffu, my_seed, l);
        unsigned long long h = mix64(sd ^ (V4_S0_ROW_SALT + (unsigned long long)x));
        unsigned int row0 = 0u, row1 = 0u;
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) {
            h = mix64(h);
            const unsigned int v = (unsigned int)h;
            st[v5ls_sw(x, k4)] = v;
            if (k4 == 0) row0 = v;
            if (k4 == 1) row1 = v;
        }
        const unsigned long long hs = v5_fast_state_fold(row0, row1, x);
        if (x == (unsigned int)l) hs_mine = hs;
    }
    __syncwarp();

    const unsigned int inv00 = r0_0 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;
    const unsigned int inv01 = r1_0 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;
    const unsigned int inv10 = r0_1 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;
    const unsigned int inv11 = r1_1 * 0xC2B2AE35u + (tig * 2u) * 0x85EBCA6Bu;

    for (unsigned int step = 1u; step <= K; step++) {
        asm volatile("cp.async.wait_group 0;");
        __syncwarp();
        const bool has_next = (step < K);
        const bool pad = has_next && v5_fast_is_pad_step(step + 1u, K, k_pad);
        const unsigned char* base_ptr = pad ? pbase : wbase;
        if (has_next && x < (unsigned int)NL) {
            uint4 q0, q1;
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q0.x), "=r"(q0.y), "=r"(q0.z), "=r"(q0.w) : "r"(off_cur));
            asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(q1.x), "=r"(q1.y), "=r"(q1.z), "=r"(q1.w) : "r"(off_cur + 16u));
            unsigned long long sf = mix64((unsigned long long)q0.x);
            sf = mix64(sf ^ (unsigned long long)q0.y); sf = mix64(sf ^ (unsigned long long)q0.z); sf = mix64(sf ^ (unsigned long long)q0.w);
            sf = mix64(sf ^ (unsigned long long)q1.x); sf = mix64(sf ^ (unsigned long long)q1.y); sf = mix64(sf ^ (unsigned long long)q1.z); sf = mix64(sf ^ (unsigned long long)q1.w);
            const unsigned long long raw = mix64(my_seed ^ (unsigned long long)(step + 1u) * V4_OFFSET_STEP_SALT ^ sf ^ hs_mine);
            my_off = pad ? (unsigned int)v4_barrett_mod(raw, n_pad, inv_p) : (unsigned int)v4_barrett_mod(raw, n_tiles, inv_n);
        }
        const unsigned int host_mask = (has_next && !pad)
            ? (__ballot_sync(0xffffffffu, my_off < host_tiles) & ((1u << NL) - 1u))
            : 0u;

        const unsigned int step_base = step * 0x9E3779B9u;
        const unsigned int base00 = step_base + inv00, base01 = step_base + inv01;
        const unsigned int base10 = step_base + inv10, base11 = step_base + inv11;

        #pragma unroll
        for (int l = 0; l < NL; l++) {
            const unsigned int off = __shfl_sync(0xffffffffu, my_off, l);
            const unsigned char* next_src = base_ptr + (unsigned long long)off * 1024ULL;
            const unsigned int l_off = (unsigned int)l * 2048u;

            unsigned int a[2][4], bs[4][2];
            v5ls_ldm_x4(a[0][0], a[0][1], a[0][2], a[0][3], off_a0 + l_off);
            v5ls_ldm_x4(a[1][0], a[1][1], a[1][2], a[1][3], off_a1 + l_off);
            v5ls_ldm_x4(bs[0][0], bs[0][1], bs[1][0], bs[1][1], off_b0 + l_off);
            v5ls_ldm_x4(bs[2][0], bs[2][1], bs[3][0], bs[3][1], off_b1 + l_off);
            __syncwarp();
            if (has_next && ((host_mask & (1u << l)) == 0u)) {
                v5ls_cp_async16(off_t0 + l_off, next_src + g_off0);
                v5ls_cp_async16(off_t1 + l_off, next_src + g_off1);
            }

            #pragma unroll
            for (unsigned int cg = 0; cg < 4; cg++) {
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0, d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                             : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(bs[cg][0]), "r"(bs[cg][1]));
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
                             : "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]), "r"(a[1][3]), "r"(bs[cg][0]), "r"(bs[cg][1]));
                const unsigned int j0 = (cg * 8u) * 0x85EBCA6Bu, j1 = j0 + 0x85EBCA6Bu;
                unsigned int z0 = (unsigned int)c0 ^ (base00 + j0), z1 = (unsigned int)c1 ^ (base00 + j1);
                unsigned int z2 = (unsigned int)c2 ^ (base01 + j0), z3 = (unsigned int)c3 ^ (base01 + j1);
                unsigned int z4 = (unsigned int)d0 ^ (base10 + j0), z5 = (unsigned int)d1 ^ (base10 + j1);
                unsigned int z6 = (unsigned int)d2 ^ (base11 + j0), z7 = (unsigned int)d3 ^ (base11 + j1);
                z0 *= 0x9E3779B9u; z1 *= 0x9E3779B9u; z2 *= 0x9E3779B9u; z3 *= 0x9E3779B9u;
                z4 *= 0x9E3779B9u; z5 *= 0x9E3779B9u; z6 *= 0x9E3779B9u; z7 *= 0x9E3779B9u;
                z0 ^= z0 >> 16; z1 ^= z1 >> 16; z2 ^= z2 >> 16; z3 ^= z3 >> 16;
                z4 ^= z4 >> 16; z5 ^= z5 >> 16; z6 ^= z6 >> 16; z7 ^= z7 >> 16;
                z0 *= 0x85EBCA6Bu; z1 *= 0x85EBCA6Bu; z2 *= 0x85EBCA6Bu; z3 *= 0x85EBCA6Bu;
                z4 *= 0x85EBCA6Bu; z5 *= 0x85EBCA6Bu; z6 *= 0x85EBCA6Bu; z7 *= 0x85EBCA6Bu;
                z0 ^= z0 >> 13; z1 ^= z1 >> 13; z2 ^= z2 >> 13; z3 ^= z3 >> 13;
                z4 ^= z4 >> 13; z5 ^= z5 >> 13; z6 ^= z6 >> 13; z7 ^= z7 >> 13;
                const unsigned int sb = ((cg < 2u) ? off_s_cg0 : off_s_cg2) + l_off + ((cg & 1u) * 8u);
                v5ls_st_s16(sb,        __byte_perm(z0, z1, 0x0040u));
                v5ls_st_s16(sb + 256u, __byte_perm(z2, z3, 0x0040u));
                v5ls_st_s16(sb + 512u, __byte_perm(z4, z5, 0x0040u));
                v5ls_st_s16(sb + 768u, __byte_perm(z6, z7, 0x0040u));
            }
            __syncwarp();
        }
        asm volatile("cp.async.commit_group;");
        if (has_next) {
            if (host_mask != 0u) {
                unsigned int m = host_mask;
                const unsigned int l0 = __ffs(m) - 1u;
                m &= m - 1u;
                const unsigned int off0 = __shfl_sync(0xffffffffu, my_off, l0);
                const unsigned char* hsrc0 = hbase + (unsigned long long)off0 * 1024ULL;
                const uint4 hq0 = v5ls_ld_host_v4(hsrc0 + g_off0);
                const uint4 hq1 = v5ls_ld_host_v4(hsrc0 + g_off1);
                #pragma unroll
                for (int l = 0; l < NL; l++) {
                    uint2 v;
                    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(off_sf + (unsigned int)l * 2048u));
                    const unsigned long long hs = v5_fast_state_fold(v.x, v.y, x);
                    if (x == (unsigned int)l) hs_mine = hs;
                }
                v5ls_st_smem_v4(off_t0 + l0 * 2048u, hq0);
                v5ls_st_smem_v4(off_t1 + l0 * 2048u, hq1);
                while (m != 0u) {
                    const unsigned int lk = __ffs(m) - 1u;
                    m &= m - 1u;
                    const unsigned int offk = __shfl_sync(0xffffffffu, my_off, lk);
                    const unsigned char* hsrck = hbase + (unsigned long long)offk * 1024ULL;
                    v5ls_st_smem_v4(off_t0 + lk * 2048u, v5ls_ld_host_v4(hsrck + g_off0));
                    v5ls_st_smem_v4(off_t1 + lk * 2048u, v5ls_ld_host_v4(hsrck + g_off1));
                }
            } else {
                #pragma unroll
                for (int l = 0; l < NL; l++) {
                    uint2 v;
                    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(off_sf + (unsigned int)l * 2048u));
                    const unsigned long long hs = v5_fast_state_fold(v.x, v.y, x);
                    if (x == (unsigned int)l) hs_mine = hs;
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;");
    __syncwarp();
    #pragma unroll
    for (int l = 0; l < NL; l++) {
        unsigned int* st = s_w + (unsigned int)l * 512u;
        unsigned int row4[V4_D4];
        #pragma unroll
        for (int k4 = 0; k4 < V4_D4; k4++) row4[k4] = st[v5ls_sw(x, k4)];
        b3_hash_row32(row4, st + 256u + x * 8u);
    }
    __syncwarp();
    unsigned int src_off = 256u, dst_off = 0u;
    for (unsigned int n = 32u; n > 1; n >>= 1) {
        const unsigned int parents = n / 2;
        for (unsigned int j = x; j < (unsigned int)NL * parents; j += 32u) {
            const unsigned int l = j / parents, node = j % parents;
            unsigned int* st = s_w + l * 512u;
            b3_hash_pair(st + src_off + node * 16u, st + dst_off + node * 8u);
        }
        __syncwarp();
        unsigned int temp = src_off; src_off = dst_off; dst_off = temp;
    }
    if (x < (unsigned int)NL && i0 + (unsigned long long)x < n_nonces) {
        unsigned int* src = s_w + x * 512u + src_off;
        const unsigned long long fin = (unsigned long long)src[0] | ((unsigned long long)src[1] << 32);
        unsigned long long pv[4]; pom_pow_fold(fin, p0, p1, p2, p3, pv);
        if (pom_le_leq(pv, t0, t1, t2, t3)) atomicMin(winner, i0 + (unsigned long long)x);
    }
}

extern "C" __global__ void __launch_bounds__(64) pom_mine_v5_inplace2_ldsm_w2_host_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    const unsigned char* hbase, unsigned int host_tiles,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm_host<2, 2>(wbase, n_tiles, pbase, n_pad, hbase, host_tiles, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
extern "C" __global__ void __launch_bounds__(128) pom_mine_v5_inplace3_ldsm_w4_host_seeded(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    const unsigned char* hbase, unsigned int host_tiles,
    unsigned int K, unsigned long long p0, unsigned long long p1, unsigned long long p2, unsigned long long p3,
    unsigned long long t0, unsigned long long t1, unsigned long long t2, unsigned long long t3,
    unsigned long long n_nonces, unsigned long long inv_n, unsigned long long inv_p, unsigned int k_pad,
    const unsigned long long* h10_seeds, unsigned long long* winner) {
    v5ls_walk_ldsm_host<3, 4>(wbase, n_tiles, pbase, n_pad, hbase, host_tiles, K, p0, p1, p2, p3, t0, t1, t2, t3, n_nonces, inv_n, inv_p, k_pad, h10_seeds, winner);
}
#else
extern "C" __global__ void pom_mine_v5_inplace2_ldsm_w2_host_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    const unsigned char*, unsigned int,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace3_ldsm_w4_host_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    const unsigned char*, unsigned int,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_lockstep_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_lockstep2_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace4_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace2_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace2_ldsm_w2_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace3_ldsm_w4_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace5_ldsm_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace6_ldsm_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace2_ldsm_w2_ms_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace2_ldsm_w2_msf_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*, const unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace3_ldsm_w4_ms_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace3_ldsm_w4_msf_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*, const unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace5_ldsm_ms_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace5_ldsm_msf_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*, const unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace6_ldsm_ms_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace6_ldsm_msf_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*, const unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace4_ldsm_w4_ms_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*) {}
extern "C" __global__ void pom_mine_v5_inplace4_ldsm_w4_msf_seeded(
    const unsigned char*, unsigned long long, const unsigned char*, unsigned long long,
    unsigned int, unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned long long,
    unsigned long long, unsigned long long, unsigned long long, unsigned int,
    const unsigned long long*, unsigned long long*, const unsigned long long*) {}
#endif

// Verifies a fold table against the tile bytes the contiguous walk reads: entry t must be the snippet fold of weight
// tile t (t < n_tiles) or of pad tile t - n_tiles. Counts the entries that differ. The host runs it over the whole
// table before a kernel that reads the table is used.
extern "C" __global__ void pom_check_v5_folds(
    const unsigned char* wbase, unsigned long long n_tiles, const unsigned char* pbase, unsigned long long n_pad,
    const unsigned long long* folds, unsigned int* mismatches) {
    const unsigned long long t = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_tiles + n_pad) return;
    const unsigned int* q = (const unsigned int*)(t < n_tiles ? wbase + t * 1024ULL : pbase + (t - n_tiles) * 1024ULL);
    unsigned long long sf = mix64((unsigned long long)q[0]);
    #pragma unroll
    for (int i = 1; i < 8; i++) sf = mix64(sf ^ (unsigned long long)q[i]);
    if (sf != folds[t]) atomicAdd(mismatches, 1u);
}
