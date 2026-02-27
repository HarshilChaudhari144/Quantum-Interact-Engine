#ifndef PHYSICS_HPP
#define PHYSICS_HPP

#include <vector>
#include <string>
#include <cmath>
#include <simd/simd.h>

// STO-3G primitive
struct Gaussian {
    float alpha;
    float d;
};

struct Orbital {
    std::string name;
    std::vector<Gaussian> primitives;
    int type; // 0:s, 1:px, 2:py, 3:pz
};

// Data structure passed directly to the GPU
struct AtomData {
    simd_float4 position; // Use float4 for 16-byte alignment
    simd_float4 alpha;    // .x, .y, .z will hold the 3 primitives
    simd_float4 d;        // .x, .y, .z will hold the 3 coefficients
    int type;
    int viewMode;
    float padding[2];     // Pad the rest of the 16-byte block
};

struct BondUniforms {
    int atomA_idx;
    int atomB_idx;
    float c1, c2;
    float transition;   // 0.0 to 1.0 (Morph)
    int active;         // 0: Off, 1: On
};

class Atom {
public:
    simd_float3 position;
    std::string element;
    std::vector<Orbital> orbitals;
    int selectedOrbitalIndex = 0;
    bool showCombinedDensity = false;

    Atom(std::string el, simd_float3 pos);
    
    // Returns data formatted for the Metal Buffer
    AtomData getGPUData() const;

private:
    void setupHydrogen();
    void setupCarbon();
};

namespace QuantumMath {
    // Calculates a simplified Overlap integral for visual LCAO
    float calculateOverlap(const Atom& a, const Atom& b);
    
    // Computes bonding coefficients c1, c2
    void solveBond(float S, float& c1, float& c2);
}

#endif