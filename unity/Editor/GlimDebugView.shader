// Draws the scene with a debug visualization of the lightmaps into a separate target, see GlimDebugView.cs.
// All properties are set globally between draws, so they are not declared in the Properties block.
Shader "Hidden/Glim/Debug View"
{
    SubShader
    {
        HLSLINCLUDE
        #pragma target 4.5
        #include "UnityCG.cginc"

        // same values as GlimDebugMode
        #define MODE_LIGHTMAP 0
        #define MODE_DIRECTIONAL 1
        #define MODE_SHADOWMASK 2
        #define MODE_LIGHTMAP_INDEX 3
        #define MODE_TEXEL_DENSITY 4
        #define MODE_TEXEL_STRETCH 5
        #define MODE_SURFACE 6
        #define MODE_NORMALS 7

        // same values as GlimDebugFiltering
        #define FILTERING_POINT 0
        #define FILTERING_BILINEAR 1
        #define FILTERING_BICUBIC 2

        Texture2D _GlimDebugTexture;
        Texture2D _GlimDebugAlpha;
        SamplerState sampler_point_clamp;
        SamplerState sampler_linear_clamp;
        SamplerState sampler_linear_repeat;

        float4 _GlimDebugLightmapST;
        // width and height of the lightmap, 0 without one
        float2 _GlimDebugLightmapSize;
        float _GlimDebugLightmapIndex;
        float _GlimDebugHasTexture;
        // the lightmap UVs of terrains are in UV0
        float _GlimDebugUseUV0;

        float4 _GlimDebugAlphaST;
        float _GlimDebugAlphaScale;
        // 0 for opaque materials
        float _GlimDebugCutoff;

        int _GlimDebugMode;
        int _GlimDebugFiltering;
        float _GlimDebugCentroid;
        float _GlimDebugExposure;
        float _GlimDebugTargetDensity;
        float _GlimDebugChecker;
        float _GlimDebugCheckerSize;

        struct Attributes
        {
            float4 positionOS : POSITION;
            float3 normalOS : NORMAL;
            float2 uv0 : TEXCOORD0;
            float2 uv1 : TEXCOORD1;
        };

        struct Varyings
        {
            float4 positionCS : SV_POSITION;
            float2 lightmapUV : TEXCOORD0;
            float2 uv : TEXCOORD1;
            // relative to the camera, the derivatives are not precise enough far from the origin otherwise
            float3 positionVS : TEXCOORD2;
            float3 normalWS : TEXCOORD3;
            // evaluated inside of the triangle, the center of a partially covered pixel can be outside of it
            centroid float2 lightmapUVCentroid : TEXCOORD4;
        };

        Varyings vert(Attributes input)
        {
            Varyings o;
            float3 positionWS = mul(unity_ObjectToWorld, float4(input.positionOS.xyz, 1.0)).xyz;
            o.positionCS = mul(UNITY_MATRIX_VP, float4(positionWS, 1.0));
            o.positionVS = mul(UNITY_MATRIX_V, float4(positionWS, 1.0)).xyz;
            o.normalWS = UnityObjectToWorldNormal(input.normalOS);
            float2 lightmapUV = _GlimDebugUseUV0 > 0.5 ? input.uv0 : input.uv1;
            o.lightmapUV = lightmapUV * _GlimDebugLightmapST.xy + _GlimDebugLightmapST.zw;
            o.lightmapUVCentroid = o.lightmapUV;
            o.uv = input.uv0 * _GlimDebugAlphaST.xy + _GlimDebugAlphaST.zw;
            return o;
        }

        // Same as DecodeLightmap, but unity_Lightmap_HDR is only set by Unity when it binds the lightmap
        float3 DecodeLightmapColor(float4 color)
        {
            #if defined(UNITY_LIGHTMAP_DLDR_ENCODING)
                #ifdef UNITY_COLORSPACE_GAMMA
                    return color.rgb * 2.0;
                #else
                    return color.rgb * 4.59479380;
                #endif
            #elif defined(UNITY_LIGHTMAP_RGBM_ENCODING)
                #ifdef UNITY_COLORSPACE_GAMMA
                    return color.rgb * color.a * 5.0;
                #else
                    return color.rgb * pow(max(color.a, 0.0), 2.2) * 34.4932404;
                #endif
            #else
                return color.rgb;
            #endif
        }

        // Cubic B-spline with 4 bilinear taps
        float4 SampleBicubic(float2 uv)
        {
            float2 size = _GlimDebugLightmapSize;
            float2 position = uv * size - 0.5;
            float2 base = floor(position);
            float2 f = position - base;
            float2 f2 = f * f;
            float2 f3 = f2 * f;
            float2 w0 = (1.0 - f) * (1.0 - f) * (1.0 - f) / 6.0;
            float2 w1 = (3.0 * f3 - 6.0 * f2 + 4.0) / 6.0;
            float2 w3 = f3 / 6.0;
            float2 w2 = 1.0 - w0 - w1 - w3;
            float2 g0 = w0 + w1;
            float2 g1 = w2 + w3;
            float2 uv0 = (base - 0.5 + w1 / g0) / size;
            float2 uv1 = (base + 1.5 + w3 / g1) / size;

            return
                _GlimDebugTexture.SampleLevel(sampler_linear_clamp, float2(uv0.x, uv0.y), 0) * g0.x * g0.y +
                _GlimDebugTexture.SampleLevel(sampler_linear_clamp, float2(uv1.x, uv0.y), 0) * g1.x * g0.y +
                _GlimDebugTexture.SampleLevel(sampler_linear_clamp, float2(uv0.x, uv1.y), 0) * g0.x * g1.y +
                _GlimDebugTexture.SampleLevel(sampler_linear_clamp, float2(uv1.x, uv1.y), 0) * g1.x * g1.y;
        }

        // The encoded values are filtered, like in a shader that samples the lightmap
        float4 SampleLightmapTexture(float2 uv)
        {
            float4 value;
            if (_GlimDebugFiltering == FILTERING_POINT)
            {
                value = _GlimDebugTexture.SampleLevel(sampler_point_clamp, uv, 0);
            }
            else if (_GlimDebugFiltering == FILTERING_BILINEAR)
            {
                value = _GlimDebugTexture.SampleLevel(sampler_linear_clamp, uv, 0);
            }
            else
            {
                value = SampleBicubic(uv);
            }
            return value;
        }

        // Box filtered checker, https://iquilezles.org/articles/checkerfiltering/
        float Checker(float2 position, float2 dx, float2 dy)
        {
            float2 w = max(abs(dx), abs(dy)) + 0.001;
            float2 i = 2.0 * (abs(frac((position - 0.5 * w) * 0.5) - 0.5) - abs(frac((position + 0.5 * w) * 0.5) - 0.5)) / w;
            return 0.5 - 0.5 * i.x * i.y;
        }

        // x: -1 blue, 0 green, 1 red. Same colors as the legend in GlimDebugView.cs
        float3 Heatmap(float x)
        {
            float3 low = float3(0.05, 0.15, 1.0);
            float3 middle = float3(0.1, 0.8, 0.15);
            float3 high = float3(1.0, 0.08, 0.03);
            return x < 0.0 ? lerp(middle, low, saturate(-x)) : lerp(middle, high, saturate(x));
        }

        float3 IndexColor(float index)
        {
            float hue = frac(index * 0.61803399);
            float3 rgb = saturate(abs(frac(hue + float3(0.0, 2.0 / 3.0, 1.0 / 3.0)) * 6.0 - 3.0) - 1.0);
            return lerp(1.0, rgb, 0.75);
        }

        float4 frag(Varyings input) : SV_Target
        {
            // screen space derivatives, before anything is discarded
            // always from the pixel centers, centroid positions are not evenly spaced
            float2 texel = input.lightmapUV * _GlimDebugLightmapSize;
            float2 texelDx = ddx(texel);
            float2 texelDy = ddy(texel);
            float3 positionDx = ddx(input.positionVS);
            float3 positionDy = ddy(input.positionVS);

            float2 lightmapUV = _GlimDebugCentroid > 0.5 ? input.lightmapUVCentroid : input.lightmapUV;
            texel = lightmapUV * _GlimDebugLightmapSize;

            float alpha = _GlimDebugAlpha.Sample(sampler_linear_repeat, input.uv).a * _GlimDebugAlphaScale;
            if (_GlimDebugCutoff > 0.0)
            {
                clip(alpha - _GlimDebugCutoff);
            }

            float3 viewDirection = unity_OrthoParams.w > 0.5 ? float3(0, 0, 1) : normalize(-input.positionVS);
            float3 normalWS = normalize(input.normalWS + 1e-6);
            float3 normalVS = mul((float3x3)UNITY_MATRIX_V, normalWS);
            float shading = lerp(0.35, 1.0, abs(dot(normalVS, viewDirection)));

            float3 normalColor = normalWS * 0.5 + 0.5;
            #ifndef UNITY_COLORSPACE_GAMMA
                // the target is linear, a component of 0 should be displayed as 0.5
                normalColor = GammaToLinearSpace(normalColor);
            #endif

            // renderers without a lightmap
            if (_GlimDebugLightmapSize.x <= 0.0)
            {
                // the only view that doesn't need one
                if (_GlimDebugMode == MODE_NORMALS)
                {
                    return float4(normalColor, 1.0);
                }
                return float4(shading * 0.12.xxx, 1.0);
            }

            float3 color = 0.0;

            if (_GlimDebugMode == MODE_LIGHTMAP || _GlimDebugMode == MODE_DIRECTIONAL || _GlimDebugMode == MODE_SHADOWMASK)
            {
                if (_GlimDebugHasTexture < 0.5)
                {
                    return float4(shading * 0.12.xxx, 1.0);
                }

                float4 value = SampleLightmapTexture(lightmapUV);
                if (_GlimDebugMode == MODE_LIGHTMAP)
                {
                    color = DecodeLightmapColor(value) * _GlimDebugExposure;
                }
                else if (_GlimDebugMode == MODE_DIRECTIONAL)
                {
                    color = value.rgb;
                }
                else
                {
                    // the 4th light as white
                    color = saturate(value.rgb + value.a);
                }
                color = any(isnan(color)) ? float3(1, 0, 1) : clamp(color, 0.0, 65000.0);
            }
            else if (_GlimDebugMode == MODE_LIGHTMAP_INDEX)
            {
                color = IndexColor(_GlimDebugLightmapIndex) * shading;
            }
            else if (_GlimDebugMode == MODE_SURFACE)
            {
                color = shading;
            }
            else if (_GlimDebugMode == MODE_NORMALS)
            {
                color = normalColor;
            }
            else
            {
                float determinant = texelDx.x * texelDy.y - texelDx.y * texelDy.x;
                float texelArea = abs(determinant);
                float worldArea = length(cross(positionDx, positionDy));

                if (_GlimDebugMode == MODE_TEXEL_DENSITY)
                {
                    float density = sqrt(texelArea / max(worldArea, 1e-20));
                    // red and blue at 4 times more and less texels
                    color = Heatmap(log2(max(density / _GlimDebugTargetDensity, 1e-6)) * 0.5) * shading;
                }
                else
                {
                    // how far the surface moves for each texel, the ratio of the singular values is the stretch
                    float3 tangentU = positionDx * texelDy.y - positionDy * texelDx.y;
                    float3 tangentV = positionDy * texelDx.x - positionDx * texelDy.x;
                    float uu = dot(tangentU, tangentU);
                    float vv = dot(tangentV, tangentV);
                    float uv = dot(tangentU, tangentV);
                    float center = (uu + vv) * 0.5;
                    float radius = sqrt((uu - vv) * (uu - vv) * 0.25 + uv * uv);
                    float smallest = center - radius;
                    // collapsed charts don't cover any area in the lightmap
                    bool collapsed = texelArea <= 1e-5 * (dot(texelDx, texelDx) + dot(texelDy, texelDy)) || smallest <= 0.0;
                    float stretch = sqrt((center + radius) / max(smallest, 1e-30));
                    color = (collapsed ? float3(1, 0, 1) : Heatmap(log2(stretch) * 0.5)) * shading;
                }
            }

            if (_GlimDebugChecker > 0.5)
            {
                float size = _GlimDebugCheckerSize;
                color *= lerp(1.0, 0.3, Checker(texel / size, texelDx / size, texelDy / size));
            }

            return float4(color, 1.0);
        }
        ENDHLSL

        Pass
        {
            Name "Cull Off"
            Cull Off ZWrite On ZTest LEqual
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }

        Pass
        {
            Name "Cull Front"
            Cull Front ZWrite On ZTest LEqual
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }

        Pass
        {
            Name "Cull Back"
            Cull Back ZWrite On ZTest LEqual
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            ENDHLSL
        }
    }
}
