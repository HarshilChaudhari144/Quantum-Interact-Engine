#include <metal_stdlib>
using namespace metal;

// Matches Physics.hpp GPUBasisFunction
struct GPUBasisFunction {
    float4 center;     // .xyz = position, .w = type
    float4 alphas;     // .xyz = 3 alpha primitives
    float4 coeffs;     // .xyz = 3 contraction coefficients
};

// Matches Renderer.hpp GlobalUniforms
struct GlobalUniforms {
    float4x4 mvp;
    float4x4 invView;
    float4x4 invProj;
    float4 cameraPos;
    
    float time;
    int basisCount;
    int selectedMO;
    int selectedAO;    
    
    int viewMode;
    int clippingActive;
    float clippingZ;
    float resolutionScale; // Matches updated C++ struct
};

// --- PHYSICS ENGINE ---

float get_norm(float alpha, int type) {
    float s_norm = pow(2.0 * alpha / 3.14159265, 0.75);
    if (type == 0) return s_norm; 
    if (type <= 3) return s_norm * sqrt(4.0 * alpha); 
    if (type <= 6) return s_norm * (4.0 * alpha);
    return s_norm * (4.0 * alpha) / sqrt(3.0);
}

float evaluate_phi(float3 p, GPUBasisFunction bf) {
    float3 r_vec = p - bf.center.xyz;
    float r2 = dot(r_vec, r_vec);
    int type = int(bf.center.w);
    
    float phi = 0.0;
    for(int i = 0; i < 3; i++) {
        float alpha = bf.alphas[i];
        float d = bf.coeffs[i];
        phi += d * get_norm(alpha, type) * exp(-alpha * r2);
    }
    
    if (type == 0) { /* S */ }
    else if (type == 1) phi *= r_vec.x;
    else if (type == 2) phi *= r_vec.y;
    else if (type == 3) phi *= r_vec.z;
    else if (type == 4) phi *= (r_vec.x * r_vec.y);
    else if (type == 5) phi *= (r_vec.y * r_vec.z);
    else if (type == 6) phi *= (r_vec.z * r_vec.x);
    else if (type == 7) phi *= (r_vec.x * r_vec.x - r_vec.y * r_vec.y);
    else if (type == 8) phi *= (2.0 * r_vec.z * r_vec.z - r_vec.x * r_vec.x - r_vec.y * r_vec.y);
    
    return phi;
}

// --- RENDER PIPELINE ---

struct VertexOut {
    float4 pos [[position]];
    float2 uv;
};

vertex VertexOut vertex_main(uint vid [[vertex_id]]) {
    VertexOut out;
    float2 tex = float2((vid << 1) & 2, vid & 2);
    out.pos = float4(tex * 2.0 - 1.0, 0.0, 1.0);
    out.uv = tex;
    return out;
}

// PASS 1: Volumetric Raymarching (Calculates Quantum Data)
fragment float4 fragment_main(VertexOut in [[stage_in]],
                               constant GlobalUniforms &uni  [[buffer(0)]],
                               constant GPUBasisFunction *bfs [[buffer(1)]],
                               constant float *matrixData     [[buffer(2)]]) 
{
    float4 target_ndc = float4(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, 0.0, 1.0);
    float4 target_view = uni.invProj * target_ndc;
    target_view /= target_view.w;
    
    float3 rayOrigin = uni.cameraPos.xyz;
    float3 rayDir = normalize((uni.invView * float4(target_view.xyz, 0.0)).xyz);
    
    const int maxSteps = 110; 
    const float stepSize = 0.15;
    float3 accumColor = float3(0.0);
    float accumAlpha = 0.0;
    
    float t = 0.5; 
    
    for (int i = 0; i < maxSteps; i++) {
        float3 p = rayOrigin + rayDir * t;
        t += stepSize;
        
        if (uni.clippingActive != 0 && p.z > uni.clippingZ) continue;

        float val = 0.0;
        float3 stepColor = float3(0.0);

        if (uni.viewMode == 0) { // MO Mode
            for (int mu = 0; mu < uni.basisCount; mu++) {
                val += matrixData[mu * uni.basisCount + uni.selectedMO] * evaluate_phi(p, bfs[mu]);
            }
            stepColor = (val > 0) ? float3(0.0, 0.8, 1.0) : float3(1.0, 0.0, 0.8);
        } 
        else if (uni.viewMode == 1) { // Density Mode
            float phis[64];
            int limit = min(uni.basisCount, 64);
            for(int mu=0; mu<limit; mu++) phis[mu] = evaluate_phi(p, bfs[mu]);
            
            for (int mu = 0; mu < limit; mu++) {
                for (int nu = 0; nu < limit; nu++) {
                    val += matrixData[mu * uni.basisCount + nu] * phis[mu] * phis[nu];
                }
            }
            stepColor = float3(0.85, 0.95, 1.0);
        }
        else if (uni.viewMode == 2) { // AO Mode
            if (uni.selectedAO < uni.basisCount) {
                val = evaluate_phi(p, bfs[uni.selectedAO]);
            }
            stepColor = (val > 0) ? float3(0.0, 0.8, 1.0) : float3(1.0, 0.0, 0.8);
        }

        float density = abs(val);
        float opacity = saturate(density * 1.5); 
        
        if (opacity > 0.001) {
            float weight = (1.0 - accumAlpha) * opacity;
            accumColor += stepColor * weight;
            accumAlpha += weight;
        }

        if (accumAlpha >= 0.98) break; 
    }

    return float4(accumColor, accumAlpha);
}

// PASS 2: Upscaling (Stretches the low-res result to full screen)
fragment float4 upscale_fragment(VertexOut in [[stage_in]],
                                 texture2d<float> lowResTexture [[texture(0)]]) 
{
    // Linear sampler for smooth cloud edges during upscaling
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    float4 color = lowResTexture.sample(s, in.uv);
    return color;
}