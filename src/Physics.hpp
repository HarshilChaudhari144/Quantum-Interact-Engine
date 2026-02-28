#ifndef PHYSICS_HPP
#define PHYSICS_HPP

#include <vector>
#include <string>
#include <simd/simd.h>
#include <Eigen/Dense>

// Standard STO-3G: 3 Primitives per Contracted Gaussian
struct GaussianPrimitive {
    float alpha; // Exponent
    float d;     // Contraction coefficient
};

enum class ShellType { S = 0, Px = 1, Py = 2, Pz = 3 };

struct BasisFunction {
    simd_float3 center;
    ShellType type;
    std::vector<GaussianPrimitive> primitives;
    int atomIndex; 
};

// Data structure for the Metal Compute Shader (Aligned to 16 bytes)
struct GPUBasisFunction {
    simd_float4 center;     // .xyz = pos, .w = type
    simd_float4 alphas;     // [0..2] = alphas, [3] = padding
    simd_float4 coeffs;     // [0..2] = coeffs, [3] = padding
};

struct Atom {
    std::string element;
    simd_float3 position;
    int atomicNumber;
};

class Molecule {
public:
    std::vector<Atom> atoms;
    std::vector<BasisFunction> basisSet;

    // --- Quantum Matrices (Eigen) ---
    Eigen::MatrixXf densityMatrix;     // P
    Eigen::MatrixXf coefficientMatrix; // C
    Eigen::MatrixXf overlapMatrix;     // S
    
    // --- Energy State ---
    float totalEnergy = 0.0f;
    float nuclearEnergy = 0.0f;
    float electronicEnergy = 0.0f;
    
    // --- Lifecycle/Sync Flags ---
    uint32_t geometryVersion = 0;
    bool isRHFConverged = false;
    int lastIterationCount = 0;   // New: Track how many steps were taken
    float lastDeltaE = 0.0f;      // New: Track the final error margin

    void addAtom(std::string element, simd_float3 pos);
    void updateAtomPosition(int index, simd_float3 newPos);
    void buildBasisSet(); 
    
    // Physical Calculations
    void calculateNuclearRepulsion();
    
    // Preparation for GPU
    std::vector<GPUBasisFunction> getGPUBasisData() const;
    int getTotalElectrons() const;

private:
    void addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx);
};

#endif