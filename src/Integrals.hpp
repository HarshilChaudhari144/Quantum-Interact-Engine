// Integrals.hpp
#ifndef INTEGRALS_HPP
#define INTEGRALS_HPP

#include "Physics.hpp"
#include <map>
#include <vector>

namespace Integrals {
    // Phase 1: Matrix Assembly (Updated for Shell-based Cartesian->Spherical mapping)
    void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V);
    
    // Schwarz Screening Precomputation
    void computeSchwarzBounds(Molecule& mol);

    // 2-Electron Repulsion (ERI)
    float computeERI(const BasisFunction& a, const BasisFunction& b, 
                    const BasisFunction& c, const BasisFunction& d);

    // RI Density Fitting ERIs
    float computeERI3(const BasisFunction& a, const BasisFunction& b, const AuxiliaryBasisFunction& P);
    float computeERI2(const AuxiliaryBasisFunction& P, const AuxiliaryBasisFunction& Q);

    // --- NEW: Spherical Harmonics ---
    
    // Returns the transformation coefficients mapping a Spherical D-orbital to its Cartesian components
    struct SphericalComponent { ShellType cartType; float weight; };
    std::vector<SphericalComponent> getSphericalExpansion(ShellType type);
    
    // --- NEW: DFT Grid Mathematics ---
    
    // Calculates the Becke weight for a point relative to a specific atom index
    float calculateBeckeWeight(const Molecule& mol, int atomIdx, simd_float3 point);

    // Provides Lebedev-Laikov angular points and weights for a sphere
    struct LebedevPoint { simd_float3 pos; float w; };
    std::vector<LebedevPoint> getLebedevGrid(int order);

    // --- Low-Level Analytical Helpers ---
    struct LVector { int x, y, z; int l_total; };
    LVector getL(ShellType type);
    float overlapPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    float kineticPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    float nuclearPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB, simd_float3 C);
    float eriPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB,
                       const BasisFunction& c, int pC, const BasisFunction& d, int pD);
    float boys(int m, float t);
    float overlap1D(int l1, int l2, float PA, float PB, float gamma);

    // LDA Exchange-Correlation
    float evaluateSlaterExchange(float density);
    float evaluateVWNCorrelation(float density);
}

#endif