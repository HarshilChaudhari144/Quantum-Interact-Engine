#ifndef PHYSICS_HPP
#define PHYSICS_HPP

#include <vector>
#include <string>
#include <simd/simd.h>
#include <Eigen/Dense>

// --- Physical Constants ---
constexpr float ANGSTROM_TO_BOHR = 1.8897259886f;
constexpr float BOHR_TO_ANGSTROM = 1.0f / ANGSTROM_TO_BOHR;

// Standard STO-3G: 3 Primitives per Contracted Gaussian
struct GaussianPrimitive {
    float alpha; // Exponent
    float d;     // Contraction coefficient
};

// ShellType expanded to include the 6 pure Cartesian d-orbitals (l=2)
enum class ShellType { 
    S = 0, 
    Px = 1, Py = 2, Pz = 3,
    Dxx = 4, Dyy = 5, Dzz = 6, 
    Dxy = 7, Dxz = 8, Dyz = 9 
};

// --- NEW ENUMS: Engine Configuration ---
enum class BasisType { STO_3G, SIX_31G };
enum class TheoryType { HF, DFT };

struct BasisFunction {
    simd_float3 center;
    ShellType type;
    std::vector<GaussianPrimitive> primitives;
    int atomIndex; 
};

// --- NEW STRUCT: For Density Fitting (RI) Auxiliary Basis ---
struct AuxiliaryBasisFunction {
    simd_float3 center;
    ShellType type;
    std::vector<GaussianPrimitive> primitives;
    int atomIndex;
};

// --- NEW STRUCT: For Numerical DFT Integration Grid ---
struct GridPoint {
    simd_float3 position;
    float weight;
};

// Data structure for the Metal Compute Shader (Aligned to 16 bytes)
struct GPUBasisFunction {
    simd_float4 center;     // .xyz = position, .w = ShellType (cast to float)
    simd_float4 alphas;     // [0..2] = exponents, [3] = padding/unused
    simd_float4 coeffs;     // [0..2] = contraction coefficients,[3] = padding/unused
};

struct Atom {
    std::string element;
    simd_float3 position; // Now explicitly stored in Bohrs internally
    int atomicNumber;
};

class Molecule {
public:
    std::vector<Atom> atoms;
    std::vector<BasisFunction> basisSet;

    // --- NEW: Advanced Architecture Data ---
    BasisType currentBasis = BasisType::STO_3G;
    std::vector<AuxiliaryBasisFunction> auxiliaryBasisSet;
    std::vector<GridPoint> integrationGrid;
    Eigen::MatrixXf schwarzBounds; // Precomputed J_max for integral screening

    // --- Quantum Matrices (UHF Dual-Spin System) ---
    Eigen::MatrixXf overlapMatrix;          // S (Shared by both spins)
    
    Eigen::MatrixXf densityMatrixAlpha;     // P_alpha
    Eigen::MatrixXf densityMatrixBeta;      // P_beta
    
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
    float nuclearEnergy = 0.0f;       // Will be calculated in Hartrees
    float electronicEnergy = 0.0f;    // Will be calculated in Hartrees
    
    // --- Lifecycle/Sync Flags ---
    uint32_t geometryVersion = 0;
    bool isConverged = false;      
    int lastIterationCount = 0;   
    float lastDeltaE = 0.0f;      

    void addAtom(std::string element, simd_float3 pos);
    void updateAtomPosition(int index, simd_float3 newPos);
    void buildBasisSet(); 
    
    // --- NEW: Generator Declarations ---
    void buildAuxiliaryBasis();
    void buildIntegrationGrid();

    void calculateNuclearRepulsion();
    
    std::vector<GPUBasisFunction> getGPUBasisData() const;
    int getTotalElectrons() const;
    
    // Helper to automatically assign electrons to alpha/beta based on total charge
    void assignElectrons(int charge = 0, int multiplicity = 1);

private:
    void addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx);
    void add631G(int atomicNumber, simd_float3 pos, int atomIdx); // NEW: Split-valence generator
};

#endif