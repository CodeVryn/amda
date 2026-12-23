// Wave32 GQA prefill for aligned groups of 16 queries. Operands are the
// original strided GGML tensors. No rearrangement or intermediate score matrix.
typedef _Float16 half;
typedef half H8 __attribute__((ext_vector_type(8), aligned(2)));
typedef float F8 __attribute__((ext_vector_type(8), aligned(4)));
typedef struct {
    const float *q;
    const half *k, *v, *mask;
    const void *sinks, *kv_max, *indices;
    float *dst;
    void *partials;
    float scale, bias, m0, m1;
    unsigned hlog;
    float softcap;
    int dq;
    unsigned divisor[3];
    int heads, batch, qs, qh, qb, dk, keys, kv_heads, kv_batch, ks, kh;
    long kb;
    int vs, vh;
    long vb;
    int mr, mh, mb, ms;
    long mhs, mbs, indexed[5];
} Attention;
_Static_assert(sizeof(Attention) == 256 && __builtin_offsetof(Attention, ms) == 196, "FA ABI");

static inline float other(unsigned lane, float x) {
    union {
        float f;
        int i;
    } a = {x};
    a.i = __builtin_amdgcn_ds_bpermute((lane ^ 16) * 4, a.i);
    return a.f;
}
#define MMA __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12
__attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32))) void
amda_ggml_wmma128(Attention a) {
    const unsigned lane = __builtin_amdgcn_workitem_id_x();
    const unsigned col = lane & 15, off = (lane >> 4) * 8;
    const unsigned row = __builtin_amdgcn_workgroup_id_x() * 16 + col;
    const unsigned h = __builtin_amdgcn_workgroup_id_y();
    const unsigned g = h / (a.heads / a.kv_heads);
    const float *q = a.q + 2L * (row * (long)a.qs + h * (long)a.qh) + off;
    const half *k = a.k + 2L * g * a.kh;
    const half *v = a.v + 2L * g * a.vh;
    const half *mask = a.mask + row * (long)a.ms + off;
    float *out = a.dst + ((long)row * a.heads + h) * 128 + off;
    H8 query[8];
    F8 dst[8] = {};
    for (int i = 0; i < 8; i++)
        query[i] = __builtin_convertvector(*(const F8 *)(q + 16 * i), H8);
    float prev = -__builtin_inff(), den = 0;
    for (int t = 0; t < a.keys; t += 16) {
        F8 dot = {};
        const half *kk = k + 2L * (t + col) * a.ks + off;
        for (int i = 0; i < 8; i++)
            dot = MMA(*(const H8 *)(kk + 16 * i), query[i], dot);
        F8 score = dot * a.scale + __builtin_convertvector(*(const H8 *)(mask + t), F8);
        float high = prev;
        for (int i = 0; i < 8; i++)
            high = __builtin_fmaxf(high, score[i]);
        high = __builtin_fmaxf(high, other(lane, high));
        // Never subtract -inf from itself, including for fully masked rows.
        float safe = high == -__builtin_inff() ? 0 : high;
        float rescale = __builtin_exp2f((prev - safe) * 1.4426950408889634f);
        H8 p;
        float sum = 0;
        for (int i = 0; i < 8; i++) {
            float x = __builtin_exp2f((score[i] - safe) * 1.4426950408889634f);
            p[i] = (half)x;
            sum += x;
        }
        den = den * rescale + (sum + other(lane, sum));
        prev = high;
        for (int i = 0; i < 8; i++) {
            H8 val;
            for (int j = 0; j < 8; j++)
                val[j] = v[2L * (t + off + j) * a.vs + 16 * i + col];
            dst[i] = MMA(val, p, dst[i] * rescale);
        }
    }
    float inv = den == 0 ? 0 : 1 / den;
    for (int i = 0; i < 8; i++)
        *(F8 *)(out + 16 * i) = dst[i] * inv;
}
