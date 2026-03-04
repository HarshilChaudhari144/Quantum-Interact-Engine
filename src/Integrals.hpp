#ifndef INTEGRALS_HPP
#define INTEGRALS_HPP

#include "Physics.hpp"

namespace Integrals {
    // Phase 1: 1-Electron Matrices (T: Kinetic, V: Potential)
    void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V);
    
    // --- NEW: Schwarz Screening Precomputation ---
    void computeSchwarzBounds(Molecule& mol);

    // Phase 2: 2-Electron Repulsion (ERI)
    float computeERI(const BasisFunction& a, const BasisFunction& b, 
                    const BasisFunction& c, const BasisFunction& d);

    // --- NEW: Density Fitting (RI) 2-Center and 3-Center ERIs ---
    float computeERI3(const BasisFunction& a, const BasisFunction& b, const AuxiliaryBasisFunction& P);
    float computeERI2(const AuxiliaryBasisFunction& P, const AuxiliaryBasisFunction& Q);

    // --- Mathematical Helpers ---

    // Structure mapping ShellType to cartesian angular momentum (lx, ly, lz)
    struct LVector { 
        int x, y, z; 
        int l_total; 
    };
    
    // Returns the corresponding cartesian angular momentum components for a given shell
    LVector getL(ShellType type);

    // Calculates the overlap integral <a|b>
    float overlapPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    
    // Calculates the analytic kinetic energy integral <a|-1/2 del^2|b>
    float kineticPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB);
    
    // Calculates the nuclear attraction integral <a|1/rC|b>
    float nuclearPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB, simd_float3 C);
    
    // Core ERI evaluator over 4 primitives, handling Gaussian Product Theorem exponential decay (K_AB, K_CD)
    float eriPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB,
                       const BasisFunction& c, int pC, const BasisFunction& d, int pD);

    // Recursive 1D analytical integral helper (Obara-Saika)
    float overlap1D(int l1, int l2, float PA, float PB, float gamma);

    // --- Special Functions ---

    // The Boys Function: Fm(t). Used for all multi-center Gaussian integrals.
    // m: order (related to total angular momentum), t: exponent/distance product
    float boys(int m, float t);
    
    // Specialized case for S-orbitals (m=0)
    float boys0(float t);

    // Calculates the N constant required for <phi|phi> = 1
    // Handles Cartesian normalization for S, P, and D types.
    float normalization(float alpha, ShellType type);

    // --- NEW: DFT Exchange-Correlation (XC) Evaluators ---
    // Evaluates the Local Density Approximation (LDA) Exchange component
    float evaluateSlaterExchange(float density);
    // Evaluates the Local Density Approximation (LDA) VWN Correlation component
    float evaluateVWNCorrelation(float density);
}

#endif