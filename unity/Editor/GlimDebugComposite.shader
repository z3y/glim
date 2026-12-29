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

            float4 frag(Varyings input) : SV_Target
            {
                return float4(_GlimDebugTarget.SampleLevel(sampler_point_clamp, input.uv, 0).rgb, 1.0);
            }
            ENDHLSL
        }
    }
}
