// One Wave32 per row. Explicit byte offsets refer to the packed GGML launch
// arguments checked in prefill.rs. Load both halves before any in-place writes.
typedef struct {
    const float *x;
    void *dst;
    int cols, tokens, samples;
    long xs1, xs2, xs3, ds1, ds2, ds3;
    float eps;
    const float *weight;
    long ws[3];
    unsigned div[12];
    int dims;
    const int *position;
    float freq_scale, ext, attn, corr[2], theta;
    const float *factors;
    int sections[4];
    const long *index;
    int step;
    unsigned char neox, multi, interleaved;
} Rotary;
_Static_assert(sizeof(Rotary) == 248 && __builtin_offsetof(Rotary, index) == 232, "rotary ABI");

#define KERNEL __attribute__((amdgpu_kernel, amdgpu_flat_work_group_size(32, 32)))
static inline __attribute__((always_inline)) void rotate(Rotary a, int scatter) {
    unsigned lane = __builtin_amdgcn_workitem_id_x();
    unsigned head = __builtin_amdgcn_workgroup_id_x();
    unsigned token = __builtin_amdgcn_workgroup_id_y();
    const float *x = a.x + head * a.xs1 + token * a.xs2;
    long base = head * a.ds1 + (scatter ? a.index[token] * a.step : token * a.ds2);
    float u[4], sum = 0;
    for (int i = 0; i < 4; i++) {
        u[i] = x[lane + i * 32];
        sum += u[i] * u[i];
    }
    for (int bit = 16; bit; bit >>= 1) {
        union {
            float f;
            int i;
        } v = {sum};
        v.i = __builtin_amdgcn_ds_bpermute((lane ^ bit) * 4, v.i);
        sum += v.f;
    }
    float r = __builtin_amdgcn_rsqf(sum * (1.0f / 128) + a.eps);
    for (int i = 0; i < 2; i++) {
        int j = lane + 32 * i;
        float l = u[i] * r * a.weight[j], h = u[i + 2] * r * a.weight[j + 64];
        float phase =
            __builtin_exp2f(j * __builtin_log2f(a.theta)) * a.position[token] * a.freq_scale;
        float turns = phase * 0.15915494309189535f;
        turns -= __builtin_nearbyintf(turns);
        float c = __builtin_amdgcn_cosf(turns) * a.attn, s = __builtin_amdgcn_sinf(turns) * a.attn;
        if (scatter) {
            ((_Float16 *)a.dst)[base + j] = l * c - h * s;
            ((_Float16 *)a.dst)[base + j + 64] = l * s + h * c;
        } else {
            ((float *)a.dst)[base + j] = l * c - h * s;
            ((float *)a.dst)[base + j + 64] = l * s + h * c;
        }
    }
}
KERNEL void amda_rotary_query(Rotary a) { rotate(a, 0); }
KERNEL void amda_rotary_key(Rotary a) { rotate(a, 1); }
