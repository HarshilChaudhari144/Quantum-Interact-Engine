#include <metal_stdlib>
using namespace metal;

// Matches Physics.hpp GPUBasisFunction
struct GPUBasisFunction {
    float4 center;     // .xyz = position, .w = type (0:S, 1-3:P, 4-8:D)
    float4 alphas;     // .xyz = 3 alpha primitives
    float4 coeffs;     // .xyz = 3 contraction coefficients (d)
};

// Matches Renderer.hpp GlobalUniforms
struct GlobalUniforms {
    float4x4 mvp;
    float time;
    int basisCount;
    int selectedMO;
    int selectedAO;    
    int viewMode;      // 0: MO, 1: Density, 2: AO
    int clippingActive;
    float clippingZ;
};

// --- RANDOMNESS ENGINE (PCG) ---
uint pcg_hash(uint seed) {
    uint state = seed * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float3 get_random_in_sphere(uint seed) {
    uint h1 = pcg_hash(seed);
    uint h2 = pcg_hash(seed + 12345u);
    uint h3 = pcg_hash(seed + 67890u);
    
    float theta = (float(h1) / 4294967295.0) * 2.0 * M_PI_F;
    float cosPhi = (float(h2) / 4294967295.0) * 2.0 - 1.0;
    float sinPhi = sqrt(max(0.0, 1.0 - cosPhi * cosPhi));
    
    float u = float(h3) / 4294967295.0;
    float radius = 12.0 * pow(u, 0.4); 
    
    return float3(radius * sinPhi * cos(theta), 
                  radius * sinPhi * sin(theta), 
                  radius * cosPhi);
}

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

// --- COMPUTE KERNEL ---

kernel void compute_points(device float4 *vertices         [[buffer(0)]],
                           constant GPUBasisFunction *bfs  [[buffer(1)]],
                           constant GlobalUniforms &uni    [[buffer(2)]],
                           device float *matrixData        [[buffer(3)]],
                           uint id [[thread_position_in_grid]]) 
{
    uint seed = id + uint(uni.time * 1000.0);
    float3 worldP = get_random_in_sphere(seed);
    float val = 0.0;

    if (uni.viewMode == 0) {
        for (int mu = 0; mu < uni.basisCount; mu++) {
            val += matrixData[mu * uni.basisCount + uni.selectedMO] * evaluate_phi(worldP, bfs[mu]);
        }
    } 
    else if (uni.viewMode == 1) {
        for (int mu = 0; mu < uni.basisCount; mu++) {
            float phi_mu = evaluate_phi(worldP, bfs[mu]);
            for (int nu = 0; nu < uni.basisCount; nu++) {
                val += matrixData[mu * uni.basisCount + nu] * phi_mu * evaluate_phi(worldP, bfs[nu]);
            }
        }
    }
    else if (uni.viewMode == 2) {
        if (uni.selectedAO < uni.basisCount) {
            val = evaluate_phi(worldP, bfs[uni.selectedAO]);
        }
    }

    vertices[id] = float4(worldP, val);
}

// --- RENDER PIPELINE ---

struct VertexOut {
    float4 pos [[position]];
    float point_size [[point_size]];
    float4 color;
    float val;
};

vertex VertexOut vertex_main(const device float4 *pts [[buffer(0)]],
                             constant GlobalUniforms &uni [[buffer(1)]],
                             uint vid [[vertex_id]]) {
    VertexOut out;
    float4 data = pts[vid];
    out.val = data.w;

    float threshold = (uni.viewMode == 1) ? 0.005 : 0.001;
    
    if (abs(out.val) < threshold || (uni.clippingActive != 0 && data.z > uni.clippingZ)) {
        out.pos = float4(2.0, 2.0, 2.0, 1.0); 
        return out;
    }

    out.pos = uni.mvp * float4(data.xyz, 1.0);
    
    // Dynamic size: Points grow larger in dense areas to fill volume
    float density = abs(out.val);
    out.point_size = (uni.viewMode == 1) ? 6.0 : 8.0 + clamp(density * 30.0, 0.0, 20.0);

    if (uni.viewMode == 0 || uni.viewMode == 2) {
        if (out.val > 0.0) out.color = float4(0.0, 0.8, 1.0, 1.0); 
        else               out.color = float4(1.0, 0.0, 0.8, 1.0); 
    } else {
        out.color = float4(0.85, 0.95, 1.0, 1.0);
    }
    
    return out;
}

fragment float4 fragment_main(VertexOut in [[stage_in]], float2 uv [[point_coord]]) {
    float dist = length(uv - 0.5);
    
    // Soft radial splat: quadratic falloff creates a smooth volumetric glow
    float falloff = saturate(1.0 - dist * 2.0);
    falloff = pow(falloff, 2.0);
    
    // Link luminous intensity to local density
    // Low alpha ensures many splats can stack without immediately hitting pure white
    float intensity = clamp(abs(in.val) * 0.15, 0.005, 0.12);
    
    return float4(in.color.rgb, falloff * intensity);
}