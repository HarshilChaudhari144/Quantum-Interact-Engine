#include <metal_stdlib>
using namespace metal;

// Matches Physics.hpp GPUBasisFunction
struct GPUBasisFunction {
    float4 center;     // .xyz = position, .w = type
    float4 alphas;     // .xyz = 3 alpha primitives
    float4 coeffs;     // .xyz = 3 contraction coefficients
};

// Matches Renderer.hpp GlobalUniforms (272 bytes, 16-byte aligned)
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
    float resolutionScale;

    float4 gridMin;
    float4 gridMax;
};

// --- PHYSICS UTILITIES (Used by Compute Kernel) ---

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
        phi += bf.coeffs[i] * get_norm(bf.alphas[i], type) * exp(-bf.alphas[i] * r2);
    }
    
    if (type == 0); // S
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

// --- VOXELIZATION COMPUTE KERNEL ---

kernel void voxelize_comp(uint3 tid [[thread_position_in_grid]],
                          texture3d<float, access::write> voxelTex [[texture(0)]],
                          constant GlobalUniforms &uni [[buffer(0)]],
                          constant GPUBasisFunction *bfs [[buffer(1)]],
                          constant float *matrixData [[buffer(2)]]) 
{
    uint3 res = uint3(voxelTex.get_width(), voxelTex.get_height(), voxelTex.get_depth());
    if (tid.x >= res.x || tid.y >= res.y || tid.z >= res.z) return;

    // Map thread ID to world space position
    float3 uvw = float3(tid) / float3(res - 1);
    float3 p = mix(uni.gridMin.xyz, uni.gridMax.xyz, uvw);

    float val = 0.0;

    if (uni.viewMode == 0) { // MO Mode
        for (int mu = 0; mu < uni.basisCount; mu++) {
            val += matrixData[mu * uni.basisCount + uni.selectedMO] * evaluate_phi(p, bfs[mu]);
        }
    } 
    else if (uni.viewMode == 1) { // Total Density Mode
        float phis[64];
        int limit = min(uni.basisCount, 64);
        for(int mu=0; mu<limit; mu++) phis[mu] = evaluate_phi(p, bfs[mu]);
        
        for (int mu = 0; mu < limit; mu++) {
            for (int nu = 0; nu < limit; nu++) {
                val += matrixData[mu * uni.basisCount + nu] * phis[mu] * phis[nu];
            }
        }
    }
    else if (uni.viewMode == 2) { // AO Mode
        if (uni.selectedAO < uni.basisCount) {
            val = evaluate_phi(p, bfs[uni.selectedAO]);
        }
    }

    voxelTex.write(val, tid);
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

// PASS 1: Volumetric Raymarching (Using 3D Voxel Texture)
fragment float4 fragment_main(VertexOut in [[stage_in]],
                               constant GlobalUniforms &uni [[buffer(0)]],
                               texture3d<float> voxelTexture [[texture(0)]]) 
{
    float4 target_ndc = float4(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0, 0.0, 1.0);
    float4 target_view = uni.invProj * target_ndc;
    target_view /= target_view.w;
    
    float3 rayOrigin = uni.cameraPos.xyz;
    float3 rayDir = normalize((uni.invView * float4(target_view.xyz, 0.0)).xyz);
    
    const int maxSteps = 128; 
    const float stepSize = 0.12;
    float3 accumColor = float3(0.0);
    float accumAlpha = 0.0;
    
    constexpr sampler s(address::clamp_to_zero, filter::linear);
    float t = 0.5; 
    
    for (int i = 0; i < maxSteps; i++) {
        float3 p = rayOrigin + rayDir * t;
        t += stepSize;
        
        if (uni.clippingActive != 0 && p.z > uni.clippingZ) continue;

        // Transform world point 'p' to [0, 1] texture space
        float3 uvw = (p - uni.gridMin.xyz) / (uni.gridMax.xyz - uni.gridMin.xyz);
        
        // Fast hardware-accelerated 3D lookup
        float val = voxelTexture.sample(s, uvw).r;
        
        float3 stepColor = (uni.viewMode == 1) ? float3(0.85, 0.95, 1.0) : 
                          ((val > 0) ? float3(0.0, 0.8, 1.0) : float3(1.0, 0.0, 0.8));

        float density = abs(val);
        float opacity = saturate(density * 1.8); 
        
        if (opacity > 0.001) {
            float weight = (1.0 - accumAlpha) * opacity;
            accumColor += stepColor * weight;
            accumAlpha += weight;
        }

        if (accumAlpha >= 0.98) break; 
        // Boundary check: exit if ray leaves the voxel grid volume
        if (any(uvw < 0.0) || any(uvw > 1.0)) {
            if (t > 5.0) break; 
        }
    }

    return float4(accumColor, accumAlpha);
}

// PASS 2: Bilinear Upscaling
fragment float4 upscale_fragment(VertexOut in [[stage_in]],
                                 texture2d<float> lowResTexture [[texture(0)]]) 
{
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    return lowResTexture.sample(s, in.uv);
}