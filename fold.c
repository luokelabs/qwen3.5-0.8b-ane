// Adds committed rows to the DeltaNet states, one thread per layer (numpy needs 4.5 ms for this, about as long as the
// ANE call). Built on first use by tree_ane.py.
//   rec = rec * exp(g[n-1]) + sum_i exp(min(0, g[n-1] - g[i])) * k[i]^T v[i]        per head
#include <arm_neon.h>
#include <dispatch/dispatch.h>
#include <math.h>
#include <stddef.h>

// Strides in elements; the last dimension of rec and v is contiguous. rec (H, K, V), k (H, T, K), v (H, T, V), g (H, T, 1)
typedef struct {
    float16_t *rec; const float16_t *k, *v, *g;
    ptrdiff_t rs[2], ks[3], vs[2], gs[2];
} Layer;
typedef struct { const Layer *l; int H, K, V, n; } Job;

static void one(void *ctx, size_t li) {
    const Job *j = ctx;
    const Layer *l = j->l + li;
    for (int h = 0; h < j->H; h++) {
        float last = l->g[h * l->gs[0] + (j->n - 1) * l->gs[1]], keep = expf(last), w[j->n];
        for (int i = 0; i < j->n; i++) w[i] = expf(fminf(0, last - l->g[h * l->gs[0] + i * l->gs[1]]));
        for (int r = 0; r < j->K; r++) {
            float16_t *out = l->rec + h * l->rs[0] + r * l->rs[1];
            float acc[j->V];
            for (int d = 0; d < j->V; d++) acc[d] = out[d] * keep;
            for (int i = 0; i < j->n; i++) {
                float c = w[i] * l->k[h * l->ks[0] + i * l->ks[1] + r * l->ks[2]];
                const float16_t *v = l->v + h * l->vs[0] + i * l->vs[1];
                for (int d = 0; d < j->V; d++) acc[d] += c * v[d];
            }
            for (int d = 0; d < j->V; d++) out[d] = acc[d];
        }
    }
}

void fold(const Layer *l, int layers, int H, int K, int V, int n) {
    Job j = {l, H, K, V, n};
    dispatch_apply_f(layers, DISPATCH_APPLY_AUTO, &j, one);
}
