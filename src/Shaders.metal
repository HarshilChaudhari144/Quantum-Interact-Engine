#include <metal_stdlib>
using namespace metal;

// Matches Physics.hpp GPUBasisFunction
struct GPUBasisFunction {
    float4 center;     // .xyz = position, .w = ShellType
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
    float resolutionScale;

    float4 gridMin;
    float4 gridMax;
};

// --- PHYSICS UTILITIES ---

float get_norm(float alpha, int type) {
    float s_norm = pow(2.0 * alpha / 3.14159265, 0.75);
    if (type == 0) return s_norm; // S
    if (type <= 3) return s_norm * sqrt(4.0 * alpha); // Px, Py, Pz
    
    // Both Cartesian (4-9) and Spherical (10-14) D-orbitals 
    // use the same base normalization for their components.
    if (type <= 6) return s_norm * (4.0 * alpha) / sqrt(3.0); // Dxx, Dyy, Dzz
    return s_norm * (4.0 * alpha); // Dxy, Dxz, Dyz and all Spherical D
}

float evaluate_phi(float3 p, GPUBasisFunction bf) {
    float3 r = p - bf.center.xyz;
    float r2 = dot(r, r);
    int type = int(bf.center.w + 0.5);
    
    // Radial Part (Contracted Gaussian)
    float phi = 0.0;
    for(int i = 0; i < 3; i++) {
        if (bf.alphas[i] > 0.0) {
            phi += bf.coeffs[i] * get_norm(bf.alphas[i], type) * exp(-bf.alphas[i] * r2);
        }
    }
    
    // Spatial Polynomial Part (Angular)
    float spatial = 1.0;
    
    if (type == 0); // S: 1.0
    else if (type == 1) spatial = r.x; // Px
    else if (type == 2) spatial = r.y; // Py
    else if (type == 3) spatial = r.z; // Pz
    
    // Cartesian D-Orbitals (Standard 6)
    else if (type == 4) spatial = r.x * r.x; // Dxx
    else if (type == 5) spatial = r.y * r.y; // Dyy
    else if (type == 6) spatial = r.z * r.z; // Dzz
    else if (type == 7) spatial = r.x * r.y; // Dxy
    else if (type == 8) spatial = r.x * r.z; // Dxz
    else if (type == 9) spatial = r.y * r.z; // Dyz
    
    // --- NEW: Spherical D-Orbitals (Pure 5) ---
    // These mappings match Integrals.cpp expansion logic
    else if (type == 10) spatial = (r.z * r.z) - 0.5*(r.x * r.x) - 0.5*(r.y * r.y); // Dz2
    else if (type == 11) spatial = r.x * r.z; // Dxz_s
    else if (type == 12) spatial = r.y * r.z; // Dyz_s
    else if (type == 13) spatial = 0.5 * sqrt(3.0) * (r.x * r.x - r.y * r.y); // Dx2y2
    else if (type == 14) spatial = r.x * r.y; // Dxy_s
    
    return phi * spatial;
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

    float3 uvw = float3(tid) / float3(res - 1);
    float3 p = mix(uni.gridMin.xyz, uni.gridMax.xyz, uvw);

    float val = 0.0;
    int N = uni.basisCount;

    if (uni.viewMode == 0) { // MO Mode
        for (int mu = 0; mu < N; mu++) {
            val += matrixData[mu * N + uni.selectedMO] * evaluate_phi(p, bfs[mu]);
        }
    } 
    else if (uni.viewMode == 1) { // Total Density Mode
        // We use a local cache for basis evaluations to reduce redundant math
        float phis[256];
        int limit = min(N, 256);
        for(int mu=0; mu<limit; mu++) phis[mu] = evaluate_phi(p, bfs[mu]);
        
        for (int mu = 0; mu < limit; mu++) {
            for (int nu = 0; nu < limit; nu++) {
                val += matrixData[mu * N + nu] * phis[mu] * phis[nu];
            }
        }
    }
    else if (uni.viewMode == 2) { // AO Mode
        if (uni.selectedAO < N) {
            val = evaluate_phi(p, bfs[uni.selectedAO]);
        }
    }

    voxelTex.write(val, tid);
}

// --- RENDER PIPELINE (Raymarching) ---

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
    const float stepSize = 0.22; // Adjusted for larger 6-31G grids
    float3 accumColor = float3(0.0);
    float accumAlpha = 0.0;
    
    constexpr sampler s(address::clamp_to_zero, filter::linear);
    float t = 0.5; 
    
    for (int i = 0; i < maxSteps; i++) {
        float3 p = rayOrigin + rayDir * t;
        t += stepSize;
        
        if (uni.clippingActive != 0 && p.z > uni.clippingZ) continue;

        float3 uvw = (p - uni.gridMin.xyz) / (uni.gridMax.xyz - uni.gridMin.xyz);
        
        if (any(uvw < 0.0) || any(uvw > 1.0)) {
            if (t > 30.0) break; // Extended range for diffuse orbitals
            continue;
        }

        float val = voxelTexture.sample(s, uvw).r;
        
        // Color mapping: Cyan/White for Density, Blue/Magenta for MO Phases
        float3 stepColor = (uni.viewMode == 1) ? float3(0.8, 0.9, 1.0) : 
                          ((val > 0) ? float3(0.0, 0.7, 1.0) : float3(1.0, 0.0, 0.6));

        float3 edgeDist = min(uvw, 1.0 - uvw);
        float edgeFade = smoothstep(0.0, 0.05, min(edgeDist.x, min(edgeDist.y, edgeDist.z)));

        float density = abs(val) * edgeFade;
        float opacity = saturate(density * 2.0); 
        
        if (opacity > 0.001) {
            float weight = (1.0 - accumAlpha) * opacity;
            accumColor += stepColor * weight;
            accumAlpha += weight;
        }

        if (accumAlpha >= 0.95) break; 
    }

    return float4(accumColor, accumAlpha);
}

fragment float4 upscale_fragment(VertexOut in [[stage_in]],
                                 texture2d<float> lowResTexture [[texture(0)]]) 
{
    constexpr sampler s(address::clamp_to_edge, filter::linear);
    return lowResTexture.sample(s, in.uv);
}