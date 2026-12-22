// Two processes with independent device masks. Run via scripts/test_nccl_mp.sh.
// Validate every element across the one-shot boundary and repeated stage reuse.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "amda_cuda.h"
#include "amda_nccl.h"

#define CHECK(op) do {                                      \
    int status = (op);                                      \
    if (status) {                                           \
        fprintf(stderr, "%s failed (%d)\n", #op, status);   \
        return 2;                                           \
    }                                                       \
} while (0)

// All inputs and sums are small positive integers, exact in all three formats.
static uint32_t encode(float x, ncclDataType_t type) {
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    if (type == ncclFloat32) return bits;
    if (type == ncclBfloat16) return bits >> 16;
    return (bits - (112u << 23)) >> 13;
}

static unsigned value(size_t i, int rank, unsigned step) {
    return 1 + (unsigned)((i * 11 + 17 * rank + step * 7) % 47);
}

int main(int argc, char **argv) {
    ncclUniqueId id;
    if (argc != 2) return 2;
    if (!strcmp(argv[1], "id")) {
        CHECK(ncclGetUniqueId(&id));
        return fwrite(&id, sizeof(id), 1, stdout) != 1;
    }
    if (fread(&id, sizeof(id), 1, stdin) != 1) return 2;
    if (strcmp(argv[1], "0") && strcmp(argv[1], "1")) return 2;
    int rank = atoi(argv[1]), count;
    CHECK(cudaGetDeviceCount(&count));
    if (count != 1) {
        fprintf(stderr, "Rank %d expected one visible GPU, got %d\n", rank, count);
        return 2;
    }
    CHECK(cudaSetDevice(0));
    ncclComm_t comm;
    cudaStream_t stream;
    CHECK(cudaStreamCreate(&stream));
    CHECK(ncclCommInitRank(&comm, 2, id, rank));

    const size_t mib = 1u << 20;
    const size_t sizes[] = {4096, 2*mib, 2*mib + 16, 4*mib, 8*mib + 16, 4*mib};
    const ncclDataType_t types[] = {ncclFloat32, ncclFloat16, ncclBfloat16};
    const size_t capacity = 8*mib + 16;
    unsigned char *host = malloc(capacity);
    if (!host) return 2;
    void *in, *out;
    CHECK(cudaMalloc(&in, capacity));
    CHECK(cudaMalloc(&out, capacity));
    int failures = 0;
    for (size_t t = 0; t < sizeof(types)/sizeof(*types); ++t) {
        const size_t width = types[t] == ncclFloat32 ? 4 : 2;
        for (unsigned step = 0; step < sizeof(sizes)/sizeof(*sizes); ++step) {
            size_t bytes = sizes[step], n = bytes / width;
            for (size_t i = 0; i < n; ++i) {
                uint32_t bits = encode((float)value(i, rank, step), types[t]);
                memcpy(host + i*width, &bits, width);
            }
            CHECK(cudaMemcpy(in, host, bytes, cudaMemcpyHostToDevice));
            CHECK(cudaMemset(out, 0, bytes));
            CHECK(cudaDeviceSynchronize());
            CHECK(ncclAllReduce(in, out, n, types[t], ncclSum, comm, stream));
            CHECK(cudaStreamSynchronize(stream));
            CHECK(cudaMemcpy(host, out, bytes, cudaMemcpyDeviceToHost));
            size_t errors = 0;
            for (size_t i = 0; i < n; ++i) {
                uint32_t got = 0;
                memcpy(&got, host + i*width, width);
                unsigned sum = value(i, 0, step) + value(i, 1, step);
                if (got != encode((float)sum, types[t])) ++errors;
            }
            printf("rank=%d type=%d step=%u bytes=%zu mismatches=%zu/%zu\n",
                   rank, (int)types[t], step, bytes, errors, n);
            failures += errors != 0;
        }
    }
    CHECK(ncclCommDestroy(comm));
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(in));
    CHECK(cudaFree(out));
    free(host);
    return failures != 0;
}
