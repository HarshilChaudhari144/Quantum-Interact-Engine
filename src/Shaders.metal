#include <metal_stdlib>
using namespace metal;

// Matches Physics.hpp GPUBasisFunction
struct GPUBasisFunction {
    float4 center;     // .xyz = position, .w = type (0:S, 1:Px, 2:Py, 3:Pz)
    float4 alphas;     // .xyz = 3 alpha primitives
    float4 coeffs;     // .xyz = 3 contraction coefficients (d)
};

// Matches Renderer.hpp GlobalUniforms
struct GlobalUniforms {
    float4x4 mvp;
    float time;
    int basisCount;
    int selectedMO;
    int selectedAO;    // Index of the raw basis function to visualize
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
    return s_norm * sqrt(4.0 * alpha);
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
    
    if (type == 1) phi *= r_vec.x;
    else if (type == 2) phi *= r_vec.y;
    else if (type == 3) phi *= r_vec.z;
    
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
        // MO MODE: Sum( C_mu_i * phi_mu )
        for (int mu = 0; mu < uni.basisCount; mu++) {
            float coeff = matrixData[mu * uni.basisCount + uni.selectedMO];
            val += coeff * evaluate_phi(worldP, bfs[mu]);
        }
    } 
    else if (uni.viewMode == 1) {
        // DENSITY MODE: Sum_mu Sum_nu ( P_mu_nu * phi_mu * phi_nu )
        float phis[32]; 
        int limit = min(uni.basisCount, 32);
        for (int mu = 0; mu < limit; mu++) {
            phis[mu] = evaluate_phi(worldP, bfs[mu]);
        }
        for (int mu = 0; mu < limit; mu++) {
            for (int nu = 0; nu < limit; nu++) {
                val += matrixData[mu * uni.basisCount + nu] * phis[mu] * phis[nu];
            }
        }
    }
    else if (uni.viewMode == 2) {
        // AO MODE: Directly isolate a single basis function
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

    // Visibility Thresholds
    float threshold = (uni.viewMode == 1) ? 0.008 : 0.005;
    
    if (abs(out.val) < threshold || (uni.clippingActive != 0 && data.z > uni.clippingZ)) {
        out.pos = float4(2.0, 2.0, 2.0, 1.0); 
        return out;
    }

    out.pos = uni.mvp * float4(data.xyz, 1.0);
    out.point_size = (uni.viewMode == 1) ? 2.0 : 3.0;

    if (uni.viewMode == 0 || uni.viewMode == 2) {
        // Phase Coloring (AO and MO both show phase)
        if (out.val > 0.0) out.color = float4(0.0, 0.8, 1.0, 0.8);
        else               out.color = float4(1.0, 0.0, 0.8, 0.8);
    } else {
        // Density Coloring
        out.color = float4(0.9, 0.95, 1.0, 0.7);
    }
    
    return out;
}

fragment float4 fragment_main(VertexOut in [[stage_in]], float2 uv [[point_coord]]) {
    float dist = length(uv - 0.5);
    if (dist > 0.5) discard_fragment();
    
    float alpha = (0.5 - dist) * 2.0;
    float intensity = clamp(abs(in.val) * 15.0, 0.0, 1.0);
    
    return float4(in.color.rgb, alpha * intensity * in.color.a);
}