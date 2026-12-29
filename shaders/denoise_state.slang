// Copies values between the lightmap and the packed ones of the denoiser

#include "includes/denoise_state.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    float4 *lightmap;
    uint *state;
    uint texelCount;
    uint pass;
};

// must match denoiser.rs
enum StatePass : uint
{
    // half of the samples are finished
    Split = 0,
    // the lightmap gets the denoised light
    LoadResult = 1,
};

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 threadID: SV_DispatchThreadID)
{
    uint index = threadID.x;
    if (index >= Push.texelCount)
    {
        return;
    }

    switch (StatePass(Push.pass))
    {
    case StatePass::Split:
        uint indirect = index + Push.texelCount * (1 + DirectionalCount());
        StoreState(Push.state, index, uint(DenoiseValue::FirstHalfDirect), LoadTexel(Push.lightmap, index));
        StoreState(Push.state, index, uint(DenoiseValue::FirstHalfIndirect), LoadTexel(Push.lightmap, indirect));
        break;
    case StatePass::LoadResult:
        for (uint i = 0; i <= DirectionalCount(); i++)
        {
            StoreTexel(Push.lightmap, index + Push.texelCount * i, LoadState(Push.state, index, uint(DenoiseValue::Result) + i));
        }
        break;
    }
}
