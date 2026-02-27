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

enum class ShellType { S, Px, Py, Pz };

struct BasisFunction {
    simd_float3 center;
    ShellType type;
    std::vector<GaussianPrimitive> primitives;
    int atomIndex; // Which nucleus does this belong to?
};

// Data structure for the Metal Compute Shader (Aligned to 16 bytes)
struct GPUBasisFunction {
    simd_float4 center;     // .xyz = pos, .w = type
    simd_float4 alphas;     // 3 primitives + padding
    simd_float4 coeffs;     // 3 coefficients + padding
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

    // The Core Matrices (Eigen)
    // Linked to Apple Accelerate via CMake later
    Eigen::MatrixXf densityMatrix;     // P
    Eigen::MatrixXf coefficientMatrix; // C (MO Coefficients)
    Eigen::MatrixXf overlapMatrix;     // S
    
    uint32_t geometryVersion = 0;

    void addAtom(std::string element, simd_float3 pos);
    void buildBasisSet(); // Converts Atoms into BasisFunctions
    
    // Preparation for Phase 3 (Shader)
    std::vector<GPUBasisFunction> getGPUBasisData() const;
    
    // Helper to get total electrons
    int getTotalElectrons() const;

private:
    void addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx);
};

#endif