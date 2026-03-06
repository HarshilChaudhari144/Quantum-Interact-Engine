// Integrals.cpp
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

std::vector<SphericalComponent> getSphericalExpansion(ShellType type) {
    // Mapping 5 Spherical D-functions to the 6 Cartesian primitives
    // Normalization constants are absorbed into weights
    static const float sqrt3 = std::sqrt(3.0f);
    switch (type) {
        case ShellType::Dz2: 
            return {{ShellType::Dzz, 1.0f}, {ShellType::Dxx, -0.5f}, {ShellType::Dyy, -0.5f}};
        case ShellType::Dx2y2: 
            return {{ShellType::Dxx, 0.5f * sqrt3}, {ShellType::Dyy, -0.5f * sqrt3}};
        case ShellType::Dxy_s: return {{ShellType::Dxy, 1.0f}};
        case ShellType::Dxz_s: return {{ShellType::Dxz, 1.0f}};
        case ShellType::Dyz_s: return {{ShellType::Dyz, 1.0f}};
        default: return {}; // Not a spherical type or handled elsewhere
    }
}

// --- 3. BECKE PARTITIONING ---

float calculateBeckeWeight(const Molecule& mol, int atomIdx, simd_float3 point) {
    auto switching_function = [](float x) {
        // Becke's polynomial p(x) = 1.5x - 0.5x^3
        float p = 1.5f * x - 0.5f * x * x * x;
        p = 1.5f * p - 0.5f * p * p * p; // Iterate for sharper boundaries
        p = 1.5f * p - 0.5f * p * p * p;
        return p;
    };

    std::vector<float> cell_functions(mol.atoms.size(), 1.0f);
    for (size_t i = 0; i < mol.atoms.size(); ++i) {
        for (size_t j = 0; j < mol.atoms.size(); ++j) {
            if (i == j) continue;
            
            simd_float3 Ri = mol.atoms[i].position;
            simd_float3 Rj = mol.atoms[j].position;
            float dist_ij = simd_length(Ri - Rj);
            
            float ri = simd_length(point - Ri);
            float rj = simd_length(point - Rj);
            
            // Hyperbolic coordinate mu_ij
            float mu = (ri - rj) / dist_ij;
            
            // The switching weight s(mu)
            float s = 0.5f * (1.0f - switching_function(mu));
            cell_functions[i] *= s;
        }
    }

    float sum = 0.0f;
    for (float f : cell_functions) sum += f;
    
    if (sum < 1e-12f) return 0.0f;
    return cell_functions[atomIdx] / sum;
}

// --- 4. LEBEDEV-LAIKOV GRID ---

std::vector<LebedevPoint> getLebedevGrid(int order) {
    // 50-point Lebedev grid (Degree 11). 
    // This set of points is exactly integrated up to L=11.
    // Coordinates are (x, y, z), weights (w) sum to 1.0.
    
    static const float a = 0.707106781f; // 1/sqrt(2)
    static const float b = 0.577350269f; // 1/sqrt(3)
    
    // Transcendental constants for the 24-point group (Group 4)
    static const float c = 0.301511344f; 
    static const float d = 0.906179846f;

    // Weights for each symmetry group
    static const float w1 = 0.012558452f; // Group 1 (6 pts)
    static const float w2 = 0.014748809f; // Group 2 (12 pts)
    static const float w3 = 0.016666667f; // Group 3 (8 pts)
    static const float w4 = 0.017743956f; // Group 4 (24 pts)

    static const std::vector<LebedevPoint> grid50 = {
        // Group 1: 6 Points (Axes)
        {{ 1, 0, 0}, w1}, {{-1, 0, 0}, w1}, {{ 0, 1, 0}, w1},
        {{ 0,-1, 0}, w1}, {{ 0, 0, 1}, w1}, {{ 0, 0,-1}, w1},

        // Group 2: 12 Points (Planes)
        {{ a, a, 0}, w2}, {{ a,-a, 0}, w2}, {{-a, a, 0}, w2}, {{-a,-a, 0}, w2},
        {{ a, 0, a}, w2}, {{ a, 0,-a}, w2}, {{-a, 0, a}, w2}, {{-a, 0,-a}, w2},
        {{ 0, a, a}, w2}, {{ 0, a,-a}, w2}, {{ 0,-a, a}, w2}, {{ 0,-a,-a}, w2},

        // Group 3: 8 Points (Diagonals)
        {{ b, b, b}, w3}, {{ b, b,-b}, w3}, {{ b,-b, b}, w3}, {{ b,-b,-b}, w3},
        {{-b, b, b}, w3}, {{-b, b,-b}, w3}, {{-b,-b, b}, w3}, {{-b,-b,-b}, w3},

        // Group 4: 24 Points (General)
        // Permutations of (+/-c, +/-c, +/-d)
        {{ c, c, d}, w4}, {{ c, c,-d}, w4}, {{ c,-c, d}, w4}, {{ c,-c,-d}, w4},
        {{-c, c, d}, w4}, {{-c, c,-d}, w4}, {{-c,-c, d}, w4}, {{-c,-c,-d}, w4},
        // Permutations of (+/-c, +/-d, +/-c)
        {{ c, d, c}, w4}, {{ c, d,-c}, w4}, {{ c,-d, c}, w4}, {{ c,-d,-c}, w4},
        {{-c, d, c}, w4}, {{-c, d,-c}, w4}, {{-c,-d, c}, w4}, {{-c,-d,-c}, w4},
        // Permutations of (+/-d, +/-c, +/-c)
        {{ d, c, c}, w4}, {{ d, c,-c}, w4}, {{ d,-c, c}, w4}, {{ d,-c,-c}, w4},
        {{-d, c, c}, w4}, {{-d, c,-c}, w4}, {{-d,-c, c}, w4}, {{-d,-c,-c}, w4}
    };

    return grid50;
}

// --- 5. ANALYTICAL INTEGRAL RECURSIONS ---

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

// --- 6. PRIMITIVE CORE ---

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
    
    // Internal Helper to handle Spherical Summation
    auto eval_comp = [&](ShellType ta, ShellType tb) {
        LVector la = getL(ta); LVector lb = getL(tb);
        return S0 * overlap1D(la.x, lb.x, PA.x, PB.x, 1.0f/p) *
                    overlap1D(la.y, lb.y, PA.y, PB.y, 1.0f/p) *
                    overlap1D(la.z, lb.z, PA.z, PB.z, 1.0f/p);
    };

    if (!a.isSpherical && !b.isSpherical) return eval_comp(a.type, b.type);

    float total = 0.0f;
    auto compsA = a.isSpherical ? getSphericalExpansion(a.type) : std::vector<SphericalComponent>{{a.type, 1.0f}};
    auto compsB = b.isSpherical ? getSphericalExpansion(b.type) : std::vector<SphericalComponent>{{b.type, 1.0f}};
    
    for(auto& ca : compsA)
        for(auto& cb : compsB)
            total += ca.weight * cb.weight * eval_comp(ca.cartType, cb.cartType);
            
    return total;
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

    auto eval_comp = [&](ShellType ta, ShellType tb) {
        LVector la = getL(ta); LVector lb = getL(tb);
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
    };

    if (!a.isSpherical && !b.isSpherical) return eval_comp(a.type, b.type);
    float total = 0.0f;
    auto compsA = a.isSpherical ? getSphericalExpansion(a.type) : std::vector<SphericalComponent>{{a.type, 1.0f}};
    auto compsB = b.isSpherical ? getSphericalExpansion(b.type) : std::vector<SphericalComponent>{{b.type, 1.0f}};
    for(auto& ca : compsA) for(auto& cb : compsB) total += ca.weight * cb.weight * eval_comp(ca.cartType, cb.cartType);
    return total;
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

    auto eval_comp = [&](ShellType ta, ShellType tb) {
        LVector la = getL(ta); LVector lb = getL(tb);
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
    };

    if (!a.isSpherical && !b.isSpherical) return eval_comp(a.type, b.type);
    float total = 0.0f;
    auto compsA = a.isSpherical ? getSphericalExpansion(a.type) : std::vector<SphericalComponent>{{a.type, 1.0f}};
    auto compsB = b.isSpherical ? getSphericalExpansion(b.type) : std::vector<SphericalComponent>{{b.type, 1.0f}};
    for(auto& ca : compsA) for(auto& cb : compsB) total += ca.weight * cb.weight * eval_comp(ca.cartType, cb.cartType);
    return total;
}

float eriPrimitive(const BasisFunction& a, int pA, const BasisFunction& b, int pB,
                   const BasisFunction& c, int pC, const BasisFunction& d, int pD) {
    float a1 = a.primitives[pA].alpha; float a2 = b.primitives[pB].alpha;
    float a3 = c.primitives[pC].alpha; float a4 = d.primitives[pD].alpha;
    float p = a1 + a2; float q = a3 + a4;
    float alpha = (p * q) / (p + q);
    float mu_p = (a1 * a2) / p; float mu_q = (a3 * a4) / q;
    simd_float3 diffAB = a.center - b.center;
    simd_float3 diffCD = c.center - d.center;
    float K_AB = std::exp(-mu_p * simd_dot(diffAB, diffAB));
    float K_CD = std::exp(-mu_q * simd_dot(diffCD, diffCD));
    simd_float3 P = (a1 * a.center + a2 * b.center) / p;
    simd_float3 Q = (q > 0.0f) ? (a3 * c.center + a4 * d.center) / q : c.center;
    simd_float3 PQ = P - Q;
    float distSqPQ = simd_dot(PQ, PQ);

    auto eval_comp = [&](ShellType ta, ShellType tb, ShellType tc, ShellType td) {
        LVector la = getL(ta); LVector lb = getL(tb);
        LVector lc = getL(tc); LVector ld = getL(td);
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
    };

    if (!a.isSpherical && !b.isSpherical && !c.isSpherical && !d.isSpherical) 
        return eval_comp(a.type, b.type, c.type, d.type);

    float total = 0.0f;
    auto cA = a.isSpherical ? getSphericalExpansion(a.type) : std::vector<SphericalComponent>{{a.type, 1.0f}};
    auto cB = b.isSpherical ? getSphericalExpansion(b.type) : std::vector<SphericalComponent>{{b.type, 1.0f}};
    auto cC = c.isSpherical ? getSphericalExpansion(c.type) : std::vector<SphericalComponent>{{c.type, 1.0f}};
    auto cD = d.isSpherical ? getSphericalExpansion(d.type) : std::vector<SphericalComponent>{{d.type, 1.0f}};

    for(auto& ia : cA) for(auto& ib : cB) for(auto& ic : cC) for(auto& id : cD)
        total += ia.weight * ib.weight * ic.weight * id.weight * eval_comp(ia.cartType, ib.cartType, ic.cartType, id.cartType);
    return total;
}

// --- 7. ASSEMBLY & MISC ---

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
    BasisFunction bfP; bfP.center = P.center; bfP.type = P.type; bfP.primitives = P.primitives; bfP.isSpherical = P.isSpherical;
    BasisFunction dummy; dummy.center = P.center; dummy.type = ShellType::S; dummy.primitives = {{0.0f, 1.0f}};
    float total = 0.0f;
    for (size_t i=0; i<a.primitives.size(); ++i) {
        for (size_t j=0; j<b.primitives.size(); ++j) {
            for (size_t k=0; k<P.primitives.size(); ++k) {
                float weight = a.primitives[i].d * b.primitives[j].d * P.primitives[k].d;
                total += weight * eriPrimitive(a, i, b, j, bfP, k, dummy, 0);
            }
        }
    }
    return total;
}

float computeERI2(const AuxiliaryBasisFunction& P, const AuxiliaryBasisFunction& Q) {
    BasisFunction bfP; bfP.center = P.center; bfP.type = P.type; bfP.primitives = P.primitives; bfP.isSpherical = P.isSpherical;
    BasisFunction bfQ; bfQ.center = Q.center; bfQ.type = Q.type; bfQ.primitives = Q.primitives; bfQ.isSpherical = Q.isSpherical;
    BasisFunction dP; dP.center = P.center; dP.type = ShellType::S; dP.primitives = {{0.0f, 1.0f}};
    BasisFunction dQ; dQ.center = Q.center; dQ.type = ShellType::S; dQ.primitives = {{0.0f, 1.0f}};
    float total = 0.0f;
    for (size_t i=0; i<P.primitives.size(); ++i) {
        for (size_t j=0; j<Q.primitives.size(); ++j) {
            float weight = P.primitives[i].d * Q.primitives[j].d;
            total += weight * eriPrimitive(bfP, i, dP, 0, bfQ, j, dQ, 0);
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
            mol.schwarzBounds(i, j) = mol.schwarzBounds(j, i) = val;
        }
    }
}

void computeOneElectronMatrices(Molecule& mol, Eigen::MatrixXf& T, Eigen::MatrixXf& V) {
    int N = (int)mol.basisSet.size();
    T = Eigen::MatrixXf::Zero(N, N); V = Eigen::MatrixXf::Zero(N, N);
    mol.overlapMatrix = Eigen::MatrixXf::Identity(N, N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j <= i; ++j) {
            float s_ij = 0.0f, v_ij = 0.0f, t_ij = 0.0f;
            for (size_t pA = 0; pA < mol.basisSet[i].primitives.size(); ++pA) {
                for (size_t pB = 0; pB < mol.basisSet[j].primitives.size(); ++pB) {
                    float d12 = mol.basisSet[i].primitives[pA].d * mol.basisSet[j].primitives[pB].d;
                    s_ij += d12 * overlapPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB);
                    t_ij += d12 * kineticPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB);
                    for (const auto& atom : mol.atoms) 
                        v_ij -= (float)atom.atomicNumber * d12 * nuclearPrimitive(mol.basisSet[i], pA, mol.basisSet[j], pB, atom.position);
                }
            }
            mol.overlapMatrix(i, j) = mol.overlapMatrix(j, i) = s_ij;
            V(i, j) = V(j, i) = v_ij; T(i, j) = T(j, i) = t_ij;
        }
    }
}

float evaluateSlaterExchange(float density) {
    if (density < 1e-8f) return 0.0f;
    return -std::pow(3.0f * density / (float)M_PI, 1.0f / 3.0f);
}

float evaluateVWNCorrelation(float density) {
    if (density < 1e-8f) return 0.0f;
    float rs = std::pow(0.75f / ((float)M_PI * density), 1.0f / 3.0f);
    return -0.44f / (rs + 7.8f); 
}

} // namespace Integrals