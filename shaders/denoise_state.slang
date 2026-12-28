// Copies values between the lightmap and the packed ones of the denoiser

#include "includes/denoise_state.slang"

[[vk::push_constant]]
PushConstants Push;

struct PushConstants
{
    float *lightmap;
    uint *state;
    uint texelCount;
    uint pass;
    uint firstBounce; // also for terms that aren't bounces
    uint pad;
};

// must match denoiser.rs
enum StatePass : uint
{
    // half of the samples are finished
    Split = 0,
    // all samples of a bounce are finished
    NextBounce = 1,
    // the lightmap gets the denoised light
    LoadResult = 2,
    // the first bounce starts from the lightmap
    StoreInput = 3,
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

    float3 color = LoadTexel(Push.lightmap, index);
    float3 previous = Push.firstBounce != 0 ? 0.0 : LoadState(Push.state, index, uint(DenoiseValue::PreviousBounces));

    switch (StatePass(Push.pass))
    {
    case StatePass::Split:
        float3 sum = Push.firstBounce != 0 ? 0.0 : LoadState(Push.state, index, uint(DenoiseValue::FirstHalf));
        StoreState(Push.state, index, uint(DenoiseValue::FirstHalf), sum + color - previous);
        break;
    case StatePass::NextBounce:
        StoreState(Push.state, index, uint(DenoiseValue::BounceInput), max(color - previous, 0.0));
        StoreState(Push.state, index, uint(DenoiseValue::PreviousBounces), color);
        break;
    case StatePass::LoadResult:
        for (uint i = 0; i <= DirectionalCount(); i++)
        {
            StoreTexel(Push.lightmap, index + Push.texelCount * i, LoadState(Push.state, index, uint(DenoiseValue::Result) + i));
        }
        break;
    case StatePass::StoreInput:
        StoreState(Push.state, index, uint(DenoiseValue::BounceInput), color);
        break;
    }
}
