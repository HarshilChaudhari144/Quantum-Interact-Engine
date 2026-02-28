#ifndef INTEGRALS_HPP
#define INTEGRALS_HPP

#include "Physics.hpp"

namespace Integrals {
    // Phase 1: 1-Electron Matrices
    void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V);
    
    // Phase 2: 2-Electron Repulsion (The "Heavy" Part)
    // Calculates a single 4-center integral (mu nu | lambda sigma)
    float computeERI(const BasisFunction& a, const BasisFunction& b, 
                    const BasisFunction& c, const BasisFunction& d);

    // Mathematical Helpers
    float overlapPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    float kineticPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    float nuclearPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB, simd_float3 C);
    
    // The Boys Function: F0(t) = erf(sqrt(t)) / sqrt(t)
    float boys0(float t);
    float normalization(float alpha, ShellType type);
}

#endif