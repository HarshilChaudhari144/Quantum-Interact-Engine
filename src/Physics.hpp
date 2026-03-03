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

// ShellType expanded to include d-orbitals (l=2)
enum class ShellType { 
    S = 0, 
    Px = 1, Py = 2, Pz = 3,
    Dxy = 4, Dyz = 5, Dzx = 6, Dx2y2 = 7, Dz2 = 8 
};

struct BasisFunction {
    simd_float3 center;
    ShellType type;
    std::vector<GaussianPrimitive> primitives;
    int atomIndex; 
};

// Data structure for the Metal Compute Shader (Aligned to 16 bytes)
struct GPUBasisFunction {
    simd_float4 center;     // .xyz = position, .w = ShellType (cast to float)
    simd_float4 alphas;     // [0..2] = exponents, [3] = padding/unused
    simd_float4 coeffs;     // [0..2] = contraction coefficients, [3] = padding/unused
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

    // --- Quantum Matrices (UHF Dual-Spin System) ---
    Eigen::MatrixXf overlapMatrix;        // S (Shared by both spins)
    
    Eigen::MatrixXf densityMatrixAlpha;   // P_alpha
    Eigen::MatrixXf densityMatrixBeta;    // P_beta
    
    Eigen::MatrixXf coefficientMatrixAlpha; // C_alpha
    Eigen::MatrixXf coefficientMatrixBeta;  // C_beta

    // --- Orbital Energies (in eV) ---
    std::vector<float> orbitalEnergiesAlpha;
    std::vector<float> orbitalEnergiesBeta;
    
    // --- Spin State ---
    int numAlpha = 0;
    int numBeta = 0;

    // --- Energy State ---
    float totalEnergy = 0.0f;
    float nuclearEnergy = 0.0f;
    float electronicEnergy = 0.0f;
    
    // --- Lifecycle/Sync Flags ---
    uint32_t geometryVersion = 0;
    bool isConverged = false;      // Renamed from isRHFConverged
    int lastIterationCount = 0;   
    float lastDeltaE = 0.0f;      

    void addAtom(std::string element, simd_float3 pos);
    void updateAtomPosition(int index, simd_float3 newPos);
    void buildBasisSet(); 
    
    void calculateNuclearRepulsion();
    
    std::vector<GPUBasisFunction> getGPUBasisData() const;
    int getTotalElectrons() const;
    
    // Helper to automatically assign electrons to alpha/beta based on total charge
    void assignElectrons(int charge = 0, int multiplicity = 1);

private:
    void addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx);
};

#endif