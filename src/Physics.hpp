// Physics.hpp
#ifndef PHYSICS_HPP
#define PHYSICS_HPP

#include <vector>
#include <string>
#include <simd/simd.h>
#include <Eigen/Dense>
#include <deque>

// --- Physical Constants ---
constexpr float ANGSTROM_TO_BOHR = 1.8897259886f;
constexpr float BOHR_TO_ANGSTROM = 1.0f / ANGSTROM_TO_BOHR;

struct GaussianPrimitive {
    float alpha; 
    float d;     
};

// ShellType expanded: 0-3 (S,P), 4-9 (Cartesian D), 10-14 (Spherical D)
enum class ShellType { 
    S = 0, 
    Px = 1, Py = 2, Pz = 3,
    // Cartesian D (Standard 6-set)
    Dxx = 4, Dyy = 5, Dzz = 6, 
    Dxy = 7, Dxz = 8, Dyz = 9,
    // Spherical D (Pure 5-set)
    Dz2 = 10, Dxz_s = 11, Dyz_s = 12, Dx2y2 = 13, Dxy_s = 14
};

enum class BasisType { STO_3G, SIX_31G };
enum class TheoryType { HF, DFT };

struct BasisFunction {
    simd_float3 center;
    ShellType type;
    std::vector<GaussianPrimitive> primitives;
    int atomIndex;
    bool isSpherical = false; // Flag to trigger Spherical Harmonic transformation
};

struct AuxiliaryBasisFunction {
    simd_float3 center;
    ShellType type;
    std::vector<GaussianPrimitive> primitives;
    int atomIndex;
    bool isSpherical = false;
};

struct GridPoint {
    simd_float3 position;
    float weight;
};

struct GPUBasisFunction {
    simd_float4 center;     
    simd_float4 alphas;     
    simd_float4 coeffs;     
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

    BasisType currentBasis = BasisType::STO_3G;
    std::vector<AuxiliaryBasisFunction> auxiliaryBasisSet;
    std::vector<GridPoint> integrationGrid;
    Eigen::MatrixXf schwarzBounds; 

    // --- Quantum Matrices ---
    Eigen::MatrixXf overlapMatrix;          
    Eigen::MatrixXf densityMatrixAlpha;     
    Eigen::MatrixXf densityMatrixBeta;      
    Eigen::MatrixXf coefficientMatrixAlpha; 
    Eigen::MatrixXf coefficientMatrixBeta;  

    // --- DIIS History Buffers ---
    // Deque used to easily pop oldest matrices when max history is reached
    std::deque<Eigen::MatrixXf> fockHistoryAlpha;
    std::deque<Eigen::MatrixXf> errorHistoryAlpha;
    std::deque<Eigen::MatrixXf> fockHistoryBeta;
    std::deque<Eigen::MatrixXf> errorHistoryBeta;

    std::vector<float> orbitalEnergiesAlpha;
    std::vector<float> orbitalEnergiesBeta;
    
    int numAlpha = 0;
    int numBeta = 0;

    float totalEnergy = 0.0f;
    float nuclearEnergy = 0.0f;       
    float electronicEnergy = 0.0f;    
    
    uint32_t geometryVersion = 0;
    bool isConverged = false;      
    int lastIterationCount = 0;   
    float lastDeltaE = 0.0f;      

    void addAtom(std::string element, simd_float3 pos);
    void updateAtomPosition(int index, simd_float3 newPos);
    void buildBasisSet(); 
    void buildAuxiliaryBasis();
    void buildIntegrationGrid();
    void calculateNuclearRepulsion();
    
    std::vector<GPUBasisFunction> getGPUBasisData() const;
    int getTotalElectrons() const;
    void assignElectrons(int charge = 0, int multiplicity = 1);
    
    // Clear DIIS buffers (called when geometry or basis changes)
    void resetDIIS() {
        fockHistoryAlpha.clear(); errorHistoryAlpha.clear();
        fockHistoryBeta.clear();  errorHistoryBeta.clear();
    }

private:
    void addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx);
    void add631G(int atomicNumber, simd_float3 pos, int atomIdx);
};

#endif