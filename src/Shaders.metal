#include <metal_stdlib>
using namespace metal;

struct AtomData {
    float4 position; // Aligned
    float4 alpha;    // Aligned
    float4 d;        // Aligned
    int type;
    int viewMode;
    float2 padding;
};

struct BondUniforms {
    int atomA_idx;
    int atomB_idx;
    float c1, c2;
    float transition;
    int active;
};

struct GlobalUniforms {
    float4x4 mvp;
    float time;
    int atomCount;
    BondUniforms bond;
    int clippingActive;
    float clippingZ;
};

float evaluate_psi(float3 worldPos, constant AtomData &atom) {
    float3 r = worldPos - atom.position.xyz; // Use .xyz
    float r2 = dot(r, r);
    
    // Summing primitives using aligned float4 components
    float psi = (atom.d.x * exp(-atom.alpha.x * r2)) +
                (atom.d.y * exp(-atom.alpha.y * r2)) +
                (atom.d.z * exp(-atom.alpha.z * r2));
    
    if (atom.type == 1) psi *= r.x;
    else if (atom.type == 2) psi *= r.y;
    else if (atom.type == 3) psi *= r.z;
    
    return psi;
}

float3 hash31(uint seed) {
    uint3 q = uint3(seed, seed + 123456789u, seed + 987654321u);
    q = ((q >> 8u) ^ q.yzx) * 1103515245u;
    q = ((q >> 8u) ^ q.yzx) * 1103515245u;
    return float3(q) * (1.0 / float(0xffffffffu));
}

kernel void compute_points(device float4 *vertices [[buffer(0)]],
                           constant AtomData *atoms [[buffer(1)]],
                           constant GlobalUniforms &uni [[buffer(2)]],
                           uint id [[thread_position_in_grid]]) {
    
    uint seed = id + uint(uni.time * 60.0) * 1337u;
    float3 rv = hash31(seed);
    
    // --- SPHERICAL SAMPLING (Eliminates the Cube) ---
    float phi = rv.x * 2.0 * M_PI_F;
    float cosTheta = 2.0 * rv.y - 1.0;
    float sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    float radius = 10.0 * pow(rv.z, 0.333); // Points distributed in volume
    
    float3 rand_sphere = float3(radius * sinTheta * cos(phi), 
                                radius * sinTheta * sin(phi), 
                                radius * cosTheta);
    
    float4 result;
    if (uni.bond.active != 0 && uni.bond.transition > 0.01) {
        constant AtomData &atA = atoms[uni.bond.atomA_idx];
        constant AtomData &atB = atoms[uni.bond.atomB_idx];
        
        float3 center = (atA.position.xyz + atB.position.xyz) * 0.5;
        float3 worldP = center + rand_sphere;
        
        float psiA = evaluate_psi(worldP, atA);
        float psiB = evaluate_psi(worldP, atB);
        
        float psiIso = (id % 2 == 0) ? psiA : psiB;
        float psiBond = (uni.bond.c1 * psiA) + (uni.bond.c2 * psiB);
        result = float4(worldP, mix(psiIso, psiBond, uni.bond.transition));
    } 
    else {
        int atomIdx = id % uni.atomCount;
        float3 worldP = atoms[atomIdx].position.xyz + rand_sphere;
        result = float4(worldP, evaluate_psi(worldP, atoms[atomIdx]));
    }
    vertices[id] = result;
}

struct VertexOut {
    float4 pos [[position]];
    float point_size [[point_size]];
    float4 color;
    float psi;
};

// Use 'const device' to remove the writable resource warning
vertex VertexOut vertex_main(const device float4 *pts [[buffer(0)]],
                             constant GlobalUniforms &uni [[buffer(1)]],
                             uint vid [[vertex_id]]) {
    VertexOut out;
    float4 data = pts[vid];
    out.psi = data.w;

    // Discard points with virtually zero density or beyond clipping plane
    if (abs(out.psi) < 0.0001 || (uni.clippingActive != 0 && data.z > uni.clippingZ)) {
        out.pos = float4(2.0, 2.0, 2.0, 1.0); 
        return out;
    }

    out.pos = uni.mvp * float4(data.xyz, 1.0);
    out.point_size = 2.2;

    if (out.psi > 0.0) out.color = float4(0.0, 0.9, 1.0, 1.0); // Cyan
    else out.color = float4(1.0, 0.0, 0.8, 1.0);              // Magenta
    
    return out;
}

fragment float4 fragment_main(VertexOut in [[stage_in]], float2 uv [[point_coord]]) {
    float d = length(uv - 0.5);
    if (d > 0.5) discard_fragment();
    
    // Non-linear intensity to reveal nodes
    float intensity = pow(clamp(abs(in.psi) * 15.0, 0.0, 1.0), 1.4);
    float alpha = (0.5 - d) * 2.0 * intensity;
    
    return float4(in.color.rgb, clamp(alpha, 0.0, 0.6));
}