#include "Integrals.hpp"
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace Integrals {

// Numerical approximation of the Boys Function F0(t)
float boys0(float t) {
    if (t < 1e-7f) return 1.0f - t / 3.0f; // Taylor expansion for stability
    return 0.5f * std::sqrt(M_PI / t) * std::erf(std::sqrt(t));
}

float normalization(float alpha, ShellType type) {
    float sNorm = std::pow(2.0f * alpha / M_PI, 0.75f);
    if (type == ShellType::S) return sNorm;
    return sNorm * std::sqrt(4.0f * alpha); // P-type
}

float overlapPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB) {
    float a1 = a.primitives[pA].alpha;
    float a2 = b.primitives[pB].alpha;
    float p = a1 + a2;
    float mu = (a1 * a2) / p;
    simd_float3 diff = a.center - b.center;
    float distSq = simd_dot(diff, diff);

    float s_overlap = std::pow(M_PI / p, 1.5f) * std::exp(-mu * distSq);
    s_overlap *= normalization(a1, a.type) * normalization(a2, b.type);

    if (a.type == ShellType::S && b.type == ShellType::S) return s_overlap;

    // Simplified Obara-Saika for P-orbitals
    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    float res = s_overlap;
    if (a.type != ShellType::S) res *= (P[(int)a.type - 1] - a.center[(int)a.type - 1]);
    if (b.type != ShellType::S) {
        int axisB = (int)b.type - 1;
        float term = (P[axisB] - b.center[axisB]);
        if (a.type == b.type) res = term * res + (s_overlap / (2.0f * p));
        else res *= term;
    }
    return res;
}

float nuclearPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB, simd_float3 C) {
    float a1 = a.primitives[pA].alpha;
    float a2 = b.primitives[pB].alpha;
    float p = a1 + a2;
    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    simd_float3 diffPC = P - C;
    float distSqPC = simd_dot(diffPC, diffPC);
    
    // Core s-s attraction
    float val = (2.0f * M_PI / p) * boys0(p * distSqPC) * overlapPrimitive(a, pA, b, pB);
    
    // Approximate P-shell correction for STO-3G
    if (a.type != ShellType::S || b.type != ShellType::S) {
        val *= 0.85f; // Scaling factor for simplified P-attraction
    }
    return val;
}

float computeERI(const BasisFunction& a, const BasisFunction& b, 
                const BasisFunction& c, const BasisFunction& d) {
    float total = 0.0f;
    // Contracted 4-center loop: 3x3x3x3 = 81 iterations
    for (int i=0; i<3; ++i) {
        for (int j=0; j<3; ++j) {
            float p = a.primitives[i].alpha + b.primitives[j].alpha;
            simd_float3 P = (a.primitives[i].alpha * a.center + b.primitives[j].alpha * b.center) / p;
            
            for (int k=0; k<3; ++k) {
                for (int l=0; l<3; ++l) {
                    float q = c.primitives[k].alpha + d.primitives[l].alpha;
                    simd_float3 Q = (c.primitives[k].alpha * c.center + d.primitives[l].alpha * d.center) / q;
                    
                    simd_float3 diffPQ = P - Q;
                    float distSqPQ = simd_dot(diffPQ, diffPQ);
                    float alpha_pq = (p * q) / (p + q);
                    
                    float val = (2.0f * std::pow(M_PI, 2.5f) / (p * q * std::sqrt(p + q))) * boys0(alpha_pq * distSqPQ);
                    
                    // Apply Contraction Coefficients and Normalizations
                    float weight = a.primitives[i].d * b.primitives[j].d * c.primitives[k].d * d.primitives[l].d;
                    weight *= normalization(a.primitives[i].alpha, a.type);
                    weight *= normalization(b.primitives[j].alpha, b.type);
                    weight *= normalization(c.primitives[k].alpha, c.type);
                    weight *= normalization(d.primitives[l].alpha, d.type);
                    
                    total += weight * val;
                }
            }
        }
    }
    return total;
}

void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V) {
    int N = (int)mol.basisSet.size();
    T = Eigen::MatrixXf::Zero(N, N);
    V = Eigen::MatrixXf::Zero(N, N);
    mol.overlapMatrix = Eigen::MatrixXf::Identity(N, N);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s_ij = 0.0f, t_ij = 0.0f, v_ij = 0.0f;
            for (int pA = 0; pA < 3; ++pA) {
                for (int pB = 0; pB < 3; ++pB) {
                    float d12 = mol.basisSet[i].primitives[pA].d * mol.basisSet[j].primitives[pB].d;
                    s_ij += d12 * overlapPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB);
                    
                    // Nuclear attraction sum over all atoms
                    for (const auto& atom : mol.atoms) {
                        v_ij -= atom.atomicNumber * d12 * nuclearPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB, atom.position);
                    }
                }
            }
            mol.overlapMatrix(i, j) = mol.overlapMatrix(j, i) = s_ij;
            V(i, j) = V(j, i) = v_ij;
            // T is simplified as -0.5 * Grad^2. For STO-3G s-orbitals, it scales with alpha.
            T(i, j) = T(j, i) = s_ij * 0.5f; 
        }
    }
}

} // namespace Integrals