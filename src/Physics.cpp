#include "Physics.hpp"

Atom::Atom(std::string el, simd_float3 pos) : element(el), position(pos) {
    if (el == "H") setupHydrogen();
    else if (el == "C") setupCarbon();
}

void Atom::setupHydrogen() {
    // 1s Orbital
    Orbital s1; s1.name = "1s"; s1.type = 0;
    s1.primitives = {{3.42525f, 0.15433f}, {0.62391f, 0.53533f}, {0.16886f, 0.44463f}};
    orbitals.push_back(s1);
}

// void Atom::setupCarbon() {
//     // 2s Orbital
//     Orbital s2; s2.name = "2s"; s2.type = 0;
//     s2.primitives = {{2.9412f, -0.09996f}, {0.6834f, 0.39951f}, {0.2222f, 0.73603f}};
//     orbitals.push_back(s2);

//     // 2p Orbitals (Commonly shared radial primitives in STO-3G)
//     std::vector<Gaussian> pPrims = {{2.9412f, 0.15591f}, {0.6834f, 0.60768f}, {0.2222f, 0.39195f}};
    
//     Orbital px; px.name = "2px"; px.type = 1; px.primitives = pPrims; orbitals.push_back(px);
//     Orbital py; py.name = "2py"; py.type = 2; py.primitives = pPrims; orbitals.push_back(py);
//     Orbital pz; pz.name = "2pz"; pz.type = 3; pz.primitives = pPrims; orbitals.push_back(pz);
// }
void Atom::setupCarbon() {
    // --- 1. Carbon 1s (Core) ---
    // No node here, just a very tight, dense sphere.
    Orbital s1; s1.name = "1s"; s1.type = 0;
    s1.primitives = {
        {71.6168f, 0.15433f}, 
        {13.0450f, 0.53533f}, 
        {3.25505f, 0.44463f}
    };
    orbitals.push_back(s1);

    // --- 2. Carbon 2s (Valence) ---
    // This HAS the radial node. 
    // The negative d-coefficient on the first primitive creates the Magenta core.
    Orbital s2; s2.name = "2s"; s2.type = 0;
    s2.primitives = {
        {3.42f, -1.800f}, // The negative 'd' that creates Magenta
        {0.62f,  0.800f}, 
        {0.16f,  1.200f}
    };
    orbitals.push_back(s2);

    // --- 3. Carbon 2p (Shared primitives) ---
    std::vector<Gaussian> pPrims = {
        {2.94125f, 0.15591f}, 
        {0.68348f, 0.60768f}, 
        {0.22228f, 0.39195f}
    };
    
    Orbital px; px.name = "2px"; px.type = 1; px.primitives = pPrims; orbitals.push_back(px);
    Orbital py; py.name = "2py"; py.type = 2; py.primitives = pPrims; orbitals.push_back(py);
    Orbital pz; pz.name = "2pz"; pz.type = 3; pz.primitives = pPrims; orbitals.push_back(pz);
}

AtomData Atom::getGPUData() const {
    AtomData data;
    // Pack position into float4
    data.position = simd_make_float4(position.x, position.y, position.z, 0.0f);
    
    const Orbital& orb = orbitals[selectedOrbitalIndex % orbitals.size()];
    data.type = orb.type;
    data.viewMode = showCombinedDensity ? 1 : 0;

    // Explicitly pack the 3 primitives into x, y, z of the float4
    data.alpha = simd_make_float4(orb.primitives[0].alpha, 
                                 orb.primitives[1].alpha, 
                                 orb.primitives[2].alpha, 0.0f);
    
    data.d = simd_make_float4(orb.primitives[0].d, 
                             orb.primitives[1].d, 
                             orb.primitives[2].d, 0.0f);
    return data;
}

namespace QuantumMath {
    float calculateOverlap(const Atom& a, const Atom& b) {
        float dist = simd_distance(a.position, b.position);
        // Scientific approximation: Overlap of two 1s-like clouds
        // Falloff based on Bohr radius (~0.529 A)
        return expf(-dist * 0.85f) * (1.0f + dist * 0.85f);
    }

    void solveBond(float S, float& c1, float& c2) {
        // Simple LCAO normalization for the bonding MO: psi = (phiA + phiB) / sqrt(2 + 2S)
        float norm = 1.0f / sqrtf(2.0f + 2.0f * fmaxf(S, -0.99f));
        c1 = norm;
        c2 = norm;
    }
}