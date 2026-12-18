#include <dlfcn.h>
#include "mini-mma.cuh"

// All other masks use the original library. This entry point is restricted
// to the MiniCPM Q8 KV, SM87, one-sequence-per-ubatch measurement protocol.
void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * mask=dst->src[3];
    if (!mask || mask->ne[0]!=8 || dst->src[1]->ne[1]<=8) {
        using forward=void (*)(ggml_backend_cuda_context &, ggml_tensor *);
        static auto original=reinterpret_cast<forward>(
            dlsym(RTLD_NEXT,"_Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor"));
        GGML_ASSERT(original);
        original(ctx,dst);
        return;
    }
    auto * q=dst->src[0];
    auto * k=dst->src[1];
    auto * v=dst->src[2];
    GGML_ASSERT(mask->ne[1]==q->ne[1] && mask->ne[2]==1 && mask->ne[3]==1 && q->ne[1]>=8);
    GGML_ASSERT(q->ne[0]==128 && q->ne[2]==32 && q->ne[3]==1 && k->ne[2]==2);
    GGML_ASSERT(k->type==GGML_TYPE_Q8_0 && v->type==GGML_TYPE_Q8_0 && !dst->src[5]);
    GGML_ASSERT(k->ne[1]%256==0 && mask->nb[1]==16 && mask->type==GGML_TYPE_F16);
    ggml_cuda_set_device(ctx.device);
    static bool reported=false;
    if (!reported) {
        fprintf(stderr,"mini-causal SM87 active, width=%lld\n",(long long)q->ne[1]);
        reported=true;
    }
    mini_causal_mma_case<128,128,8,8>(ctx,dst);
}
