// Copies the target of the debug view over the whole scene view, see GlimDebugView.cs
Shader "Hidden/Glim/Debug View Composite"
{
    SubShader
    {
        Tags { "Queue"="Overlay" "RenderType"="Overlay" "IgnoreProjector"="True" }

        Pass
        {
            ZTest Always
            // keeps the depth of the scene, so gizmos and the grid are still occluded by it
            ZWrite Off
            Cull Off
            Blend Off

            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 4.5

            #include "UnityCG.cginc"

            Texture2D _GlimDebugTarget;
            SamplerState sampler_point_clamp;
            float _GlimDebugDither;

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
            };

            // quad corners in [-1, 1], already in clip space
            Varyings vert(float3 positionOS : POSITION)
            {
                Varyings o;
                // _ProjectionParams.x is -1 when unity renders with a flipped projection
                // 0.5 depth is inside the clip range for both conventions and reversed z
                o.positionCS = float4(positionOS.x, positionOS.y * _ProjectionParams.x, 0.5, 1.0);
                o.uv = positionOS.xy * 0.5 + 0.5;
                return o;
            }

            // Adds up to half of an 8 bit step in each direction, in the space the steps are in
            float3 Dither(float3 color, float2 pixel)
            {
                // interleaved gradient noise, Jimenez 2014
                float noise = frac(52.9829189 * frac(dot(floor(pixel), float2(0.06711056, 0.00583715))));
                float offset = (noise - 0.5) / 255.0;

                #ifdef UNITY_COLORSPACE_GAMMA
                    return max(color + offset, 0.0);
                #else
                    // the functions without Exact are approximations and not the inverse of each other
                    color = float3(LinearToGammaSpaceExact(color.r), LinearToGammaSpaceExact(color.g), LinearToGammaSpaceExact(color.b));
                    color = max(color + offset, 0.0);
                    return float3(GammaToLinearSpaceExact(color.r), GammaToLinearSpaceExact(color.g), GammaToLinearSpaceExact(color.b));
                #endif
            }

            float4 frag(Varyings input) : SV_Target
            {
                float3 color = _GlimDebugTarget.SampleLevel(sampler_point_clamp, input.uv, 0).rgb;
                if (_GlimDebugDither > 0.5)
                {
                    color = Dither(color, input.positionCS.xy);
                }
                return float4(color, 1.0);
            }
            ENDHLSL
        }
    }
}
