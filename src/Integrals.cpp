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

LVector getL(ShellType type) {
    switch (type) {
        case ShellType::Px:  return {1, 0, 0, 1};
        case ShellType::Py:  return {0, 1, 0, 1};
        case ShellType::Pz:  return {0, 0, 1, 1};
        
        case ShellType::Dxx: return {2, 0, 0, 2};
        case ShellType::Dyy: return {0, 2, 0, 2};
        case ShellType::Dzz: return {0, 0, 2, 2};
        case ShellType::Dxy: return {1, 1, 0, 2};
        case ShellType::Dxz: return {1, 0, 1, 2};
        case ShellType::Dyz: return {0, 1, 1, 2};
        
        default:             return {0, 0, 0, 0};
    }
}

// --- 3. ANALYTICAL INTEGRAL RECURSIONS (McMurchie-Davidson) ---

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

float MD_E(int i, int j, int t, float PA, float PB, float p) {
    if (t < 0 || t > i + j) return 0.0f;
    if (i == 0 && j == 0 && t == 0) return 1.0f; 
    
    if (i > 0) {
        return PA * MD_E(i - 1, j, t, PA, PB, p) + 
               MD_E(i - 1, j, t - 1, PA, PB, p) + 
               (t + 1.0f) / (2.0f * p) * MD_E(i - 1, j, t + 1, PA, PB, p);
    }
    
    return PB * MD_E(i, j - 1, t, PA, PB, p) + 
           MD_E(i, j - 1, t - 1, PA, PB, p) + 
           (t + 1.0f) / (2.0f * p) * MD_E(i, j - 1, t + 1, PA, PB, p);
}

float hermite_R(int t, int u, int v, int n, float p, float PCx, float PCy, float PCz, float RPC2) {
    if (t > 0) {
        return PCx * hermite_R(t - 1, u, v, n + 1, p, PCx, PCy, PCz, RPC2) + 
               (t > 1 ? (t - 1) * hermite_R(t - 2, u, v, n + 1, p, PCx, PCy, PCz, RPC2) : 0.0f);
    }
    if (u > 0) {
        return PCy * hermite_R(t, u - 1, v, n + 1, p, PCx, PCy, PCz, RPC2) + 
               (u > 1 ? (u - 1) * hermite_R(t, u - 2, v, n + 1, p, PCx, PCy, PCz, RPC2) : 0.0f);
    }
    if (v > 0) {
        return PCz * hermite_R(t, u, v - 1, n + 1, p, PCx, PCy, PCz, RPC2) + 
               (v > 1 ? (v - 1) * hermite_R(t, u, v - 2, n + 1, p, PCx, PCy, PCz, RPC2) : 0.0f);
    }
    
    return std::pow(-2.0f * p, n) * boys(n, p * RPC2);
}

// --- 4. PRIMITIVE INTEGRALS ---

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
    float mu = (a1 * a2) / p;
    simd_float3 diff = a.center - b.center;
    float K_AB = std::exp(-mu * simd_dot(diff, diff));
    
    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    simd_float3 PC = P - C;
    float distSqPC = simd_dot(PC, PC);
    
    LVector la = getL(a.type);
    LVector lb = getL(b.type);
    
    float val = 0.0f;
    for (int t = 0; t <= la.x + lb.x; ++t) {
        for (int u = 0; u <= la.y + lb.y; ++u) {
            for (int v = 0; v <= la.z + lb.z; ++v) {
                float Ex = MD_E(la.x, lb.x, t, P.x - a.center.x, P.x - b.center.x, p);
                float Ey = MD_E(la.y, lb.y, u, P.y - a.center.y, P.y - b.center.y, p);
                float Ez = MD_E(la.z, lb.z, v, P.z - a.center.z, P.z - b.center.z, p);
                
                float R_val = hermite_R(t, u, v, 0, p, PC.x, PC.y, PC.z, distSqPC);
                val += Ex * Ey * Ez * R_val;
            }
        }
    }
    
    return K_AB * (2.0f * M_PI / p) * val;
}

float eriPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB,
                   const BasisFunction& c, int pC, const BasisFunction& d, int pD) {
    float a1 = a.primitives[pA].alpha; float a2 = b.primitives[pB].alpha;
    float a3 = c.primitives[pC].alpha; float a4 = d.primitives[pD].alpha;
    
    float p = a1 + a2;
    float q = a3 + a4;
    float alpha = (p * q) / (p + q);
    
    float mu_p = (a1 * a2) / p;
    float mu_q = (a3 * a4) / q;
    
    simd_float3 diffAB = a.center - b.center;
    simd_float3 diffCD = c.center - d.center;
    
    float K_AB = std::exp(-mu_p * simd_dot(diffAB, diffAB));
    float K_CD = std::exp(-mu_q * simd_dot(diffCD, diffCD));
    
    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    simd_float3 Q = (q > 0.0f) ? (a3 * c.center + a4 * d.center) / q : c.center;
    simd_float3 PQ = P - Q;
    float distSqPQ = simd_dot(PQ, PQ);
    
    LVector la = getL(a.type); LVector lb = getL(b.type);
    LVector lc = getL(c.type); LVector ld = getL(d.type);
    
    float val = 0.0f;
    for (int t = 0; t <= la.x + lb.x; ++t) {
        for (int u = 0; u <= la.y + lb.y; ++u) {
            for (int v = 0; v <= la.z + lb.z; ++v) {
                float E_AB = MD_E(la.x, lb.x, t, P.x - a.center.x, P.x - b.center.x, p) *
                             MD_E(la.y, lb.y, u, P.y - a.center.y, P.y - b.center.y, p) *
                             MD_E(la.z, lb.z, v, P.z - a.center.z, P.z - b.center.z, p);
                             
                for (int tau = 0; tau <= lc.x + ld.x; ++tau) {
                    for (int nu = 0; nu <= lc.y + ld.y; ++nu) {
                        for (int phi = 0; phi <= lc.z + ld.z; ++phi) {
                            float E_CD = MD_E(lc.x, ld.x, tau, Q.x - c.center.x, Q.x - d.center.x, q) *
                                         MD_E(lc.y, ld.y, nu,  Q.y - c.center.y, Q.y - d.center.y, q) *
                                         MD_E(lc.z, ld.z, phi, Q.z - c.center.z, Q.z - d.center.z, q);
                                         
                            float sign = ((tau + nu + phi) % 2 == 1) ? -1.0f : 1.0f;
                            float R_val = hermite_R(t + tau, u + nu, v + phi, 0, alpha, PQ.x, PQ.y, PQ.z, distSqPQ);
                            
                            val += E_AB * E_CD * sign * R_val;
                        }
                    }
                }
            }
        }
    }
    
    return K_AB * K_CD * (2.0f * std::pow(M_PI, 2.5f) / (p * q * std::sqrt(p + q))) * val;
}

// --- 5. MATRIX ASSEMBLY & DENSITY FITTING ---

float computeERI(const BasisFunction& a, const BasisFunction& b, 
                const BasisFunction& c, const BasisFunction& d) {
    float total = 0.0f;
    for (size_t i=0; i<a.primitives.size(); ++i) {
        for (size_t j=0; j<b.primitives.size(); ++j) {
            for (size_t k=0; k<c.primitives.size(); ++k) {
                for (size_t l=0; l<d.primitives.size(); ++l) {
                    float weight = a.primitives[i].d * b.primitives[j].d * 
                                   c.primitives[k].d * d.primitives[l].d;
                    total += weight * eriPrimitive(a, i, b, j, c, k, d, l);
                }
            }
        }
    }
    return total;
}

float computeERI3(const BasisFunction& a, const BasisFunction& b, const AuxiliaryBasisFunction& P) {
    BasisFunction bfP; 
    bfP.center = P.center; bfP.type = P.type; bfP.primitives = P.primitives; bfP.atomIndex = P.atomIndex;
    
    // The Dummy S-Orbital Trick collapses the 4-center math perfectly into a 3-center integral
    BasisFunction dummy; 
    dummy.center = P.center; dummy.type = ShellType::S; dummy.primitives = {{0.0f, 1.0f}}; dummy.atomIndex = -1;
    
    float total = 0.0f;
    for (size_t i=0; i<a.primitives.size(); ++i) {
        for (size_t j=0; j<b.primitives.size(); ++j) {
            for (size_t k=0; k<P.primitives.size(); ++k) {
                float weight = a.primitives[i].d * b.primitives[j].d * P.primitives[k].d * 1.0f;
                total += weight * eriPrimitive(a, i, b, j, bfP, k, dummy, 0);
            }
        }
    }
    return total;
}

float computeERI2(const AuxiliaryBasisFunction& P, const AuxiliaryBasisFunction& Q) {
    BasisFunction bfP; bfP.center = P.center; bfP.type = P.type; bfP.primitives = P.primitives; bfP.atomIndex = P.atomIndex;
    BasisFunction bfQ; bfQ.center = Q.center; bfQ.type = Q.type; bfQ.primitives = Q.primitives; bfQ.atomIndex = Q.atomIndex;
    
    BasisFunction dummyP; dummyP.center = P.center; dummyP.type = ShellType::S; dummyP.primitives = {{0.0f, 1.0f}};
    BasisFunction dummyQ; dummyQ.center = Q.center; dummyQ.type = ShellType::S; dummyQ.primitives = {{0.0f, 1.0f}};
    
    float total = 0.0f;
    for (size_t i=0; i<P.primitives.size(); ++i) {
        for (size_t j=0; j<Q.primitives.size(); ++j) {
            float weight = P.primitives[i].d * 1.0f * Q.primitives[j].d * 1.0f;
            total += weight * eriPrimitive(bfP, i, dummyP, 0, bfQ, j, dummyQ, 0);
        }
    }
    return total;
}

void computeSchwarzBounds(Molecule& mol) {
    int N = (int)mol.basisSet.size();
    mol.schwarzBounds = Eigen::MatrixXf::Zero(N, N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            float val = std::sqrt(std::abs(computeERI(mol.basisSet[i], mol.basisSet[j], 
                                                      mol.basisSet[i], mol.basisSet[j])));
            mol.schwarzBounds(i, j) = val;
            mol.schwarzBounds(j, i) = val;
        }
    }
}

void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V) {
    int N = (int)mol.basisSet.size();
    T = Eigen::MatrixXf::Zero(N, N);
    V = Eigen::MatrixXf::Zero(N, N);
    mol.overlapMatrix = Eigen::MatrixXf::Identity(N, N);

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s_ij = 0.0f, v_ij = 0.0f, t_ij = 0.0f;
            for (size_t pA = 0; pA < mol.basisSet[i].primitives.size(); ++pA) {
                for (size_t pB = 0; pB < mol.basisSet[j].primitives.size(); ++pB) {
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

// --- 6. DFT EXCHANGE-CORRELATION FUNCTIONALS ---

float evaluateSlaterExchange(float density) {
    if (density < 1e-8f) return 0.0f;
    // Dirac-Slater Exchange Potential (LDA): V_x = -(3/pi * rho)^(1/3)
    return -std::pow(3.0f * density / (float)M_PI, 1.0f / 3.0f);
}

float evaluateVWNCorrelation(float density) {
    if (density < 1e-8f) return 0.0f;
    // Wigner Correlation Potential (Robust interpolation formula valid for LDA)
    float rs = std::pow(0.75f / ((float)M_PI * density), 1.0f / 3.0f);
    return -0.44f / (rs + 7.8f); 
}

} // namespace Integrals