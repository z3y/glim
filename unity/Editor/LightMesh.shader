Shader "Unlit/Light Mesh"
{
    Properties
    {
        [Enum(Point, 0, Spot, 1, Directional, 2, Area, 3, Disc, 4)] _LightType ("Light Type", Int) = 0
        _LightColor ("Light Color", Color) = (1,1,1,1)
        _LightIntensity ("Light Intensity", Float) = 1.0
        _LightSpotAngle ("Spot Angle", Range(0, 179)) = 30
        _LightDirectionalAngle ("Directional Angle", Float) = 0.526
        _LightSpotInnerPercent ("Spot Inner Percent", Float) = 80
        _LightRange ("Range", Float) = 10
        [Enum(Inverse Square, 0, Legacy BIRP, 1)] _LightFalloffType ("Falloff", Int) = 0
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" }
        Cull Front

        Pass
        {
            HLSLPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma target 5.0

            #include "UnityCG.cginc"

            uint _LightType;
            float3 _LightColor;
            float _LightIntensity;
            float _LightSpotAngle;
            float _LightDirectionalAngle;
            float _LightSpotInnerPercent;
            float _LightRange;
            uint _LightFalloffType;

            struct Attributes
            {
                float3 positionOS : POSITION;
                float2 uv0 : TEXCOORD0;
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float3 positionWS : POSITIONWS;
                float2 positionOS : POSITIONOS;
            };

            float3 CameraPositionWS()
            {
                return UNITY_MATRIX_I_V._m03_m13_m23;
            }

            Varyings vert(Attributes attributes)
            {
                Varyings o;

                float3 positionOS = attributes.positionOS;
                if (_LightType >= 3)
                {
                    positionOS.z = 0.0;
                }

                float3 positionWS = mul(UNITY_MATRIX_M, float4(positionOS, 1.0)).xyz;
                o.positionCS = mul(UNITY_MATRIX_VP, float4(positionWS, 1.0));

                o.positionWS = positionWS;
                o.positionOS = positionOS.xy;

                return o;
            }

            // https://iquilezles.org/articles/intersectors/
            float SphereIntersect(float3 ro, float3 rd, float4 sph)
            {
                float3 oc = ro - sph.xyz;
                float b = dot( oc, rd );
                float c = dot( oc, oc ) - sph.w*sph.w;
                float h = b*b - c;
                if( h<0.0 ) return -1.0;
                h = sqrt( h );
                return -b - h;
            }

            float GetSpotAngleAttenuation(float3 spotForward, float3 l, float spotScale, float spotOffset)
            {
                float cd = dot(-spotForward, l);
                float attenuation = saturate(cd * spotScale + spotOffset);
                return attenuation * attenuation;
            }

            void GetSpotScaleOffset(float outerAngle, float innerAnglePercent, out float spotScale, out float spotOffset)
            {
                float innerAngle = outerAngle / 100 * innerAnglePercent;
                innerAngle = innerAngle / 360 * UNITY_PI;
                outerAngle = outerAngle / 360 * UNITY_PI;
                float cosOuter = cos(outerAngle);
                spotScale = 1.0 / max(cos(innerAngle) - cosOuter, 1e-4);
                spotOffset = -cosOuter * spotScale;
            }

            // Mirrors LightFalloff in light.slang
            float LightFalloff(float distanceSquare)
            {
                float t = distanceSquare / max(_LightRange * _LightRange, 1e-6);
                if (_LightFalloffType == 0)
                {
                    float smoothFactor = saturate(1.0 - t * t);
                    return (smoothFactor * smoothFactor) / max(distanceSquare, 0.0001);
                }

                return saturate((1.0 - t) / 0.36) / (1.0 + 25.0 * t);
            }

            struct FragOutput
            {
                float4 color : SV_Target;
                float depth : SV_DepthGreaterEqual;
            };

            FragOutput frag(Varyings varyings)
            {
                float3 lightPosition = UNITY_MATRIX_M._m03_m13_m23;

                float objectScale = length(UNITY_MATRIX_M._m00_m10_m20);

                float3 objectForward = -normalize(UNITY_MATRIX_M._m02_m12_m22);

                float3 ro = CameraPositionWS();
                float3 rd = -normalize(ro - varyings.positionWS);

                float radius = objectScale * 0.5;

                if (_LightType == 2)
                {
                    float dist = _ProjectionParams.z;
                    lightPosition = CameraPositionWS() + objectForward * dist;
                    radius = dist * tan(radians(_LightDirectionalAngle * 0.5));
                }

                float t = SphereIntersect(ro, rd, float4(lightPosition, radius));

                float3 positionWS = ro + rd * t;

                if (_LightType >= 3)
                {
                    positionWS = varyings.positionWS;
                    float3 toCam = normalize(CameraPositionWS() - positionWS);
                    bool facingCam = dot(objectForward, toCam) < 0.0;

                    t = facingCam ? 0 : -1;

                    if (_LightType == 4 && length(varyings.positionOS) > 0.5)
                    {
                        t = -1;
                    }
                }

                float3 toLight = lightPosition - ro;
                float distanceSquare = dot(toLight, toLight);

                // Light arriving at the probe, the same as in the bake
                float attenuation = 1.0;
                if (_LightType == 0 || _LightType == 1)
                {
                    attenuation = LightFalloff(distanceSquare);
                }
                if (_LightType == 1)
                {
                    float spotScale;
                    float spotOffset;
                    GetSpotScaleOffset(_LightSpotAngle, _LightSpotInnerPercent, spotScale, spotOffset);
                    attenuation *= GetSpotAngleAttenuation(-objectForward, normalize(toLight), spotScale, spotOffset);
                }

                if (attenuation <= 0.0)
                {
                    t = -1.0;
                }

                if (t <= -1.0)
                {
                    discard;
                }

                float3 radiance = _LightColor.rgb * _LightIntensity * attenuation;

                // Area lights in the bake have a radiance of color * intensity. For the others the light is spread
                // over the solid angle of the sphere, divided by PI because the bake doesn't divide the diffuse by it.
                if (_LightType < 3)
                {
                    float sinThetaSquare = saturate(radius * radius / distanceSquare);
                    if (_LightType == 2)
                    {
                        float sinTheta = sin(radians(_LightDirectionalAngle * 0.5));
                        sinThetaSquare = sinTheta * sinTheta;
                    }

                    // 2 * (1 - cosTheta), precise for small angles
                    float solidAngleOverPi = 2.0 * sinThetaSquare / (1.0 + sqrt(1.0 - sinThetaSquare));
                    radiance /= max(solidAngleOverPi, 1e-7);
                }

                // stay in the half precision range of the cubemap
                float maxRadiance = max(radiance.r, max(radiance.g, radiance.b));
                radiance *= min(1.0, 60000.0 / max(maxRadiance, 1e-6));

                float4 color = float4(radiance, 1.0);

                float4 positionCS = mul(UNITY_MATRIX_VP, float4(positionWS, 1.0));
                float ndcDepth = positionCS.z / positionCS.w;
                #if defined(SHADER_API_GLCORE) || defined(SHADER_API_OPENGL) || defined(SHADER_API_GLES) || defined(SHADER_API_GLES3)
                    ndcDepth = ndcDepth * 0.5 + 0.5;
                #endif

                FragOutput o;
                o.color = color;
                o.depth = ndcDepth;
                return o;
            }

            ENDHLSL
        }
    }
}
