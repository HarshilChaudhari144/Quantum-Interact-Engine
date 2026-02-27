#include "Integrals.hpp"
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace Integrals {

float normalization(float alpha, ShellType type) {
    // Normalization for s-type: (2*alpha/pi)^(3/4)
    float sNorm = std::pow(2.0f * alpha / M_PI, 0.75f);
    if (type == ShellType::S) return sNorm;
    
    // Normalization for p-type: sNorm * sqrt(4*alpha)
    return sNorm * std::sqrt(4.0f * alpha);
}

float overlapPrimitive(const BasisFunction& a, int primA, 
                           const BasisFunction& b, int primB) {
    float a1 = a.primitives[primA].alpha;
    float a2 = b.primitives[primB].alpha;
    simd_float3 A = a.center;
    simd_float3 B = b.center;
    
    float sum = a1 + a2;
    float prod = a1 * a2;
    simd_float3 diff = A - B;
    float distSq = simd_dot(diff, diff);
    
    // The fundamental Gaussian Overlap Integral (s-s)
    float s_overlap = std::pow(M_PI / sum, 1.5f) * std::exp(-prod * distSq / sum);
    
    // Apply normalization constants
    s_overlap *= normalization(a1, a.type) * normalization(a2, b.type);

    // If p-orbitals are involved, apply the polynomial shift
    // This is a simplified Obara-Saika result for s and p shells
    if (a.type == ShellType::S && b.type == ShellType::S) {
        return s_overlap;
    }
    
    // Gaussian Product Center P
    simd_float3 P = (a1 * A + a2 * B) / sum;
    
    float result = s_overlap;
    if (a.type != ShellType::S) {
        int axis = (int)a.type - 1; // 0=x, 1=y, 2=z
        result *= (P[axis] - A[axis]);
    }
    if (b.type != ShellType::S) {
        int axis = (int)b.type - 1;
        // Term for <p|p> or <p|s>
        float term = (P[axis] - B[axis]);
        if (a.type == b.type) { // Delta function for same axis p-orbitals
            result = term * result + (s_overlap / (2.0f * sum));
        } else {
            result *= term;
        }
    }
    
    return result;
}

float kineticPrimitive(const BasisFunction& a, int primA, 
                           const BasisFunction& b, int primB) {
    // Kinetic energy is related to the overlap of derivatives.
    // T = <a|-1/2 grad^2|b>
    float a1 = a.primitives[primA].alpha;
    float a2 = b.primitives[primB].alpha;
    float sum = a1 + a2;
    float rReduced = (a1 * a2) / sum;
    
    simd_float3 diff = a.center - b.center;
    float distSq = simd_dot(diff, diff);
    
    float S = overlapPrimitive(a, primA, b, primB);
    
    // Kinetic energy formula for Gaussians
    // T = rReduced * (3 - 2 * rReduced * distSq) * S  (for s-orbitals)
    // We use a generalized version for s and p:
    float t_val = rReduced * (3.0f - 2.0f * rReduced * distSq) * S;
    
    // Correction for p-orbitals (simplified gradient shift)
    if (a.type != ShellType::S || b.type != ShellType::S) {
         t_val += (2.0f * a1 * a2 / sum) * S;
    }

    return t_val;
}

void computeStaticMatrices(Molecule& mol) {
    int N = (int)mol.basisSet.size();
    mol.overlapMatrix.resize(N, N);
    
    // Initialize a temporary Kinetic matrix for later use in Phase 2
    Eigen::MatrixXf kineticMatrix = Eigen::MatrixXf::Zero(N, N);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s_total = 0.0f;
            float t_total = 0.0f;

            // Sum up all primitive contributions (Contracted Gaussian)
            for (int pA = 0; pA < 3; ++pA) {
                for (int pB = 0; pB < 3; ++pB) {
                    float d1 = mol.basisSet[i].primitives[pA].d;
                    float d2 = mol.basisSet[j].primitives[pB].d;
                    
                    s_total += d1 * d2 * overlapPrimitive(mol.basisSet[i], pA, 
                                                          mol.basisSet[j], pB);
                    
                    t_total += d1 * d2 * kineticPrimitive(mol.basisSet[i], pA, 
                                                          mol.basisSet[j], pB);
                }
            }

            mol.overlapMatrix(i, j) = s_total;
            mol.overlapMatrix(j, i) = s_total; // Symmetric
            
            // Note: We store Kinetic energy separately for the EHT/UHF solvers
            // For now, we are focusing on populating the Molecule's core math state.
        }
    }
}

} // namespace Integrals