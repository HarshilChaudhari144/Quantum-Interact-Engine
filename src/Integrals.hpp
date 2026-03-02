#ifndef INTEGRALS_HPP
#define INTEGRALS_HPP

#include "Physics.hpp"

namespace Integrals {
    // Phase 1: 1-Electron Matrices (T: Kinetic, V: Potential)
    // Now internally uses analytic OS recursion for all L-levels.
    void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V);
    
    // Phase 2: 2-Electron Repulsion (ERI)
    // Calculates the (mu nu | lambda sigma) integral using Boys function recursion.
    float computeERI(const BasisFunction& a, const BasisFunction& b, 
                    const BasisFunction& c, const BasisFunction& d);

    // --- Mathematical Helpers ---

    // Calculates the overlap integral <a|b>
    float overlapPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    
    // Calculates the analytic kinetic energy integral <a|-1/2 del^2|b>
    float kineticPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    
    // Calculates the nuclear attraction integral <a|1/rC|b>
    float nuclearPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB, simd_float3 C);
    
    // --- Special Functions ---

    // The Boys Function: Fm(t). Used for all multi-center Gaussian integrals.
    // m: order (related to total angular momentum), t: exponent/distance product
    float boys(int m, float t);
    
    // Specialized case for S-orbitals (m=0)
    float boys0(float t);

    // Calculates the N constant required for <phi|phi> = 1
    // Handles Cartesian normalization for S, P, and D types.
    float normalization(float alpha, ShellType type);
}

#endif