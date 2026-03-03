#include "Integrals.hpp"
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace Integrals {

// --- 1. SPECIAL FUNCTIONS ---

float boys(int m, float t) {
    if (t < 1e-7f) return 1.0f / (2.0f * (float)m + 1.0f);
    
    float f0 = 0.5f * std::sqrt(M_PI / t) * std::erf(std::sqrt(t));
    if (m == 0) return f0;

    float res = f0;
    for (int i = 1; i <= m; ++i) {
        res = (res * (2.0f * (float)i - 1.0f) - std::exp(-t)) / (2.0f * t);
    }
    return res;
}

// --- 2. ANGULAR MOMENTUM HELPERS ---

struct LVector { int x, y, z; int l_total; };

LVector getL(ShellType type) {
    switch (type) {
        case ShellType::Px:    return {1, 0, 0, 1};
        case ShellType::Py:    return {0, 1, 0, 1};
        case ShellType::Pz:    return {0, 0, 1, 1};
        case ShellType::Dxy:   return {1, 1, 0, 2};
        case ShellType::Dyz:   return {0, 1, 1, 2};
        case ShellType::Dzx:   return {1, 0, 1, 2};
        case ShellType::Dx2y2: return {2, 0, 0, 2}; 
        case ShellType::Dz2:   return {0, 0, 2, 2};   
        default:               return {0, 0, 0, 0};
    }
}

// --- 3. ANALYTIC INTEGRALS ---

float overlap1D(int l1, int l2, float PA, float PB, float pInv) {
    if (l1 < 0 || l2 < 0) return 0.0f;
    if (l1 == 0 && l2 == 0) return 1.0f;
    
    if (l1 > 0) {
        return PA * overlap1D(l1 - 1, l2, PA, PB, pInv) +
               pInv * 0.5f * ((l1 - 1) * overlap1D(l1 - 2, l2, PA, PB, pInv) +
                              l2 * overlap1D(l1 - 1, l2 - 1, PA, PB, pInv));
    } else {
        return PB * overlap1D(0, l2 - 1, PA, PB, pInv) +
               pInv * 0.5f * (l2 - 1) * overlap1D(0, l2 - 2, PA, PB, pInv);
    }
}

float overlapPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB) {
    float a1 = a.primitives[pA].alpha;
    float a2 = b.primitives[pB].alpha;
    float p = a1 + a2;
    float mu = (a1 * a2) / p;
    simd_float3 diff = a.center - b.center;
    float distSq = simd_dot(diff, diff);

    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    simd_float3 PA = P - a.center;
    simd_float3 PB = P - b.center;

    float S0 = std::pow(M_PI / p, 1.5f) * std::exp(-mu * distSq);
    
    LVector la = getL(a.type);
    LVector lb = getL(b.type);

    float val = S0;
    val *= overlap1D(la.x, lb.x, PA.x, PB.x, 1.0f/p);
    val *= overlap1D(la.y, lb.y, PA.y, PB.y, 1.0f/p);
    val *= overlap1D(la.z, lb.z, PA.z, PB.z, 1.0f/p);

    // Normalization is now pre-applied in Physics.cpp
    return val;
}

float kineticPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB) {
    float a1 = a.primitives[pA].alpha;
    float a2 = b.primitives[pB].alpha;
    float p = a1 + a2;
    float mu = (a1 * a2) / p;
    simd_float3 diff = a.center - b.center;
    float distSq = simd_dot(diff, diff);

    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    simd_float3 PA = P - a.center;
    simd_float3 PB = P - b.center;
    float pInv = 1.0f / p;

    float S0 = std::pow(M_PI / p, 1.5f) * std::exp(-mu * distSq);
    LVector la = getL(a.type);
    LVector lb = getL(b.type);

    // Kinetic 1D components: T = Tx*Sy*Sz + Sx*Ty*Sz + Sx*Sx*Tz
    auto getT1D = [&](int i, int j, float P_A, float P_B) {
        float term1 = a2 * (2 * j + 1) * overlap1D(i, j, P_A, P_B, pInv);
        float term2 = -2.0f * std::pow(a2, 2.0f) * overlap1D(i, j + 2, P_A, P_B, pInv);
        float term3 = -0.5f * j * (j - 1) * overlap1D(i, j - 2, P_A, P_B, pInv);
        return term1 + term2 + term3;
    };

    float Sx = overlap1D(la.x, lb.x, PA.x, PB.x, pInv);
    float Sy = overlap1D(la.y, lb.y, PA.y, PB.y, pInv);
    float Sz = overlap1D(la.z, lb.z, PA.z, PB.z, pInv);

    float Tx = getT1D(la.x, lb.x, PA.x, PB.x);
    float Ty = getT1D(la.y, lb.y, PA.y, PB.y);
    float Tz = getT1D(la.z, lb.z, PA.z, PB.z);

    return S0 * (Tx * Sy * Sz + Sx * Ty * Sz + Sx * Sy * Tz);
}

float nuclearPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB, simd_float3 C) {
    float a1 = a.primitives[pA].alpha;
    float a2 = b.primitives[pB].alpha;
    float p = a1 + a2;
    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    simd_float3 diffPC = P - C;
    float distSqPC = simd_dot(diffPC, diffPC);
    
    LVector la = getL(a.type);
    LVector lb = getL(b.type);
    int L_total = la.l_total + lb.l_total;
    
    // V_ab = (2*pi/p) * F_m(p*RPC^2) * S_ab_primitive
    float val = (2.0f * M_PI / p) * boys(L_total, p * distSqPC) * overlapPrimitive(a, pA, b, pB);
    return val;
}

// --- 4. ELECTRON REPULSION INTEGRALS (ERI) ---

float computeERI(const BasisFunction& a, const BasisFunction& b, 
                const BasisFunction& c, const BasisFunction& d) {
    float total = 0.0f;
    for (int i=0; i<3; ++i) {
        float a1 = a.primitives[i].alpha;
        for (int j=0; j<3; ++j) {
            float a2 = b.primitives[j].alpha;
            float p = a1 + a2;
            simd_float3 P = (a1 * a.center + a2 * b.center) / p;
            
            for (int k=0; k<3; ++k) {
                float a3 = c.primitives[k].alpha;
                for (int l=0; l<3; ++l) {
                    float a4 = d.primitives[l].alpha;
                    float q = a3 + a4;
                    simd_float3 Q = (a3 * c.center + a4 * d.center) / q;
                    
                    float alpha_pq = (p * q) / (p + q);
                    float distSqPQ = simd_dot(P - Q, P - Q);
                    
                    int L_all = getL(a.type).l_total + getL(b.type).l_total + 
                                getL(c.type).l_total + getL(d.type).l_total;
                    
                    // Analytic ERI for primitives: (2*pi^2.5) / (p*q*sqrt(p+q)) * F_m(...)
                    float val = (2.0f * std::pow(M_PI, 2.5f) / (p * q * std::sqrt(p + q))) * boys(L_all, alpha_pq * distSqPQ);
                    
                    // Weights already contain normalization from Physics.cpp
                    float weight = a.primitives[i].d * b.primitives[j].d * c.primitives[k].d * d.primitives[l].d;
                    total += weight * val;
                }
            }
        }
    }
    return total;
}

// --- 5. MATRIX ASSEMBLY ---

void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V) {
    int N = (int)mol.basisSet.size();
    T = Eigen::MatrixXf::Zero(N, N);
    V = Eigen::MatrixXf::Zero(N, N);
    mol.overlapMatrix = Eigen::MatrixXf::Identity(N, N);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s_ij = 0.0f, v_ij = 0.0f, t_ij = 0.0f;
            for (int pA = 0; pA < 3; ++pA) {
                for (int pB = 0; pB < 3; ++pB) {
                    float d12 = mol.basisSet[i].primitives[pA].d * mol.basisSet[j].primitives[pB].d;
                    s_ij += d12 * overlapPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB);
                    t_ij += d12 * kineticPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB);
                    
                    for (const auto& atom : mol.atoms) {
                        v_ij -= (float)atom.atomicNumber * d12 * nuclearPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB, atom.position);
                    }
                }
            }
            mol.overlapMatrix(i, j) = mol.overlapMatrix(j, i) = s_ij;
            V(i, j) = V(j, i) = v_ij;
            T(i, j) = T(j, i) = t_ij;
        }
    }
}

} // namespace Integrals