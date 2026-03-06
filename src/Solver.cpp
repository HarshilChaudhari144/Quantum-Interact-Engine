// Solver.cpp
#include "Solver.hpp"
#include "Integrals.hpp"
#include <iostream>
#include <algorithm>
#include <random>
#include <cmath>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace Solver {

static constexpr float HARTREE_TO_EV = 27.2114f;

// --- Helper Functions ---

float getVSIP(const Molecule& mol, const BasisFunction& bf) {
    int z = mol.atoms[bf.atomIndex].atomicNumber;
    ShellType type = bf.type;
    float alpha = bf.primitives.empty() ? 0.0f : bf.primitives[0].alpha;

    if (z == 1) return -0.500f; 
    
    if (z == 6) { 
        if (alpha > 50.0f) return -10.500f; 
        return (type == ShellType::S) ? -0.703f : -0.433f; 
    }
    
    if (z == 8) { 
        if (alpha > 50.0f) return -20.000f; 
        return (type == ShellType::S) ? -1.187f : -0.583f; 
    }
    
    if (z == 36) { 
        if (alpha > 2000.0f) return -526.0f; 
        if (alpha > 500.0f)  return -70.0f;  
        if (alpha > 100.0f)  return -10.0f;  
        if (type >= ShellType::Dxx && type <= ShellType::Dyz) return -3.50f; 
        if (type >= ShellType::Dz2 && type <= ShellType::Dxy_s) return -3.50f;
        return (type == ShellType::S) ? -1.01f : -0.52f; 
    }
    
    return -0.5f; 
}

Eigen::MatrixXf computeOrthogonalizer(const Eigen::MatrixXf& S) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(S);
    Eigen::VectorXf invSqrtEv = es.eigenvalues().unaryExpr([](float x) {
        return (x > 1e-6f) ? 1.0f / std::sqrt(x) : 0.0f;
    });
    return es.eigenvectors() * invSqrtEv.asDiagonal() * es.eigenvectors().transpose();
}

float evaluateBasisFunction(const BasisFunction& bf, simd_float3 p) {
    auto evalCart = [&](ShellType type) {
        simd_float3 r_vec = p - bf.center;
        float r2 = simd_dot(r_vec, r_vec);
        float phi = 0.0f;
        for (const auto& prim : bf.primitives) {
            phi += prim.d * std::exp(-prim.alpha * r2);
        }
        switch (type) {
            case ShellType::S: break;
            case ShellType::Px: phi *= r_vec.x; break;
            case ShellType::Py: phi *= r_vec.y; break;
            case ShellType::Pz: phi *= r_vec.z; break;
            case ShellType::Dxx: phi *= (r_vec.x * r_vec.x); break;
            case ShellType::Dyy: phi *= (r_vec.y * r_vec.y); break;
            case ShellType::Dzz: phi *= (r_vec.z * r_vec.z); break;
            case ShellType::Dxy: phi *= (r_vec.x * r_vec.y); break;
            case ShellType::Dxz: phi *= (r_vec.x * r_vec.z); break;
            case ShellType::Dyz: phi *= (r_vec.y * r_vec.z); break;
            default: break;
        }
        return phi;
    };

    if (bf.isSpherical) {
        auto components = Integrals::getSphericalExpansion(bf.type);
        float total = 0.0f;
        for (const auto& comp : components) {
            total += comp.weight * evalCart(comp.cartType);
        }
        return total;
    }
    return evalCart(bf.type);
}

bool applyDIIS(std::deque<Eigen::MatrixXf>& fHistory, 
               std::deque<Eigen::MatrixXf>& eHistory, 
               Eigen::MatrixXf& extrapolatedF) {
    size_t n = fHistory.size();
    if (n < 2) return false;

    Eigen::MatrixXf B = Eigen::MatrixXf::Zero(n + 1, n + 1);
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j <= i; ++j) {
            float val = (eHistory[i].array() * eHistory[j].array()).sum();
            B(i, j) = B(j, i) = val;
        }
    }

    for (size_t i = 0; i < n; ++i) {
        B(i, n) = B(n, i) = -1.0f;
    }
    B(n, n) = 0.0f;

    Eigen::VectorXf rhs = Eigen::VectorXf::Zero(n + 1);
    rhs(n) = -1.0f;

    // Fixed warning: Move computation options to template parameters
    Eigen::VectorXf coeffs = B.jacobiSvd<Eigen::ComputeThinU | Eigen::ComputeThinV>().solve(rhs);

    extrapolatedF = Eigen::MatrixXf::Zero(fHistory[0].rows(), fHistory[0].cols());
    for (size_t i = 0; i < n; ++i) {
        extrapolatedF += coeffs(i) * fHistory[i];
    }

    return true;
}

void solveEHT(Molecule& mol) {
    Eigen::MatrixXf T, V;
    Integrals::computeOneElectronMatrices(mol, T, V);
    int N = (int)mol.basisSet.size();
    if (N == 0) return;

    Eigen::MatrixXf H = Eigen::MatrixXf::Zero(N, N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float Hii = getVSIP(mol, mol.basisSet[i]);
            float Hjj = getVSIP(mol, mol.basisSet[j]);
            if (i == j) H(i, i) = Hii;
            else H(i, j) = 0.5f * K_WH * mol.overlapMatrix(i, j) * (Hii + Hjj);
        }
    }

    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXf> es(H, mol.overlapMatrix);
    mol.orbitalEnergiesAlpha.clear();
    mol.orbitalEnergiesBeta.clear();
    for (int i = 0; i < N; ++i) {
        float energyEV = es.eigenvalues()[i] * HARTREE_TO_EV;
        mol.orbitalEnergiesAlpha.push_back(energyEV);
        mol.orbitalEnergiesBeta.push_back(energyEV); 
    }
    
    mol.densityMatrixAlpha = Eigen::MatrixXf::Zero(N, N);
    mol.densityMatrixBeta = Eigen::MatrixXf::Zero(N, N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int m = 0; m < mol.numAlpha; ++m)
                mol.densityMatrixAlpha(i, j) += es.eigenvectors()(i, m) * es.eigenvectors()(j, m);
            for (int m = 0; m < mol.numBeta; ++m)
                mol.densityMatrixBeta(i, j) += es.eigenvectors()(i, m) * es.eigenvectors()(j, m);
        }
    }
    mol.coefficientMatrixAlpha = es.eigenvectors();
    mol.coefficientMatrixBeta = es.eigenvectors();
}

void solveUHF(Molecule& mol, const Config& config, int maxIterations, float tolerance) {
    if (mol.densityMatrixAlpha.norm() < 1e-3) {
        solveEHT(mol);
        mol.densityMatrixBeta *= 0.95f; 
    }

    Eigen::MatrixXf T, V;
    Integrals::computeOneElectronMatrices(mol, T, V);
    Eigen::MatrixXf Hcore = T + V;
    Eigen::MatrixXf S = mol.overlapMatrix;
    Eigen::MatrixXf X = computeOrthogonalizer(S);
    
    int N = (int)mol.basisSet.size();
    float prevEnergy = 0.0f;
    mol.isConverged = false;

    if (config.useSchwarz) Integrals::computeSchwarzBounds(mol);

    Eigen::MatrixXf V_aux_inv;
    int N_aux = (int)mol.auxiliaryBasisSet.size();
    if (config.useRI && N_aux > 0) {
        Eigen::MatrixXf V_aux = Eigen::MatrixXf::Zero(N_aux, N_aux);
        for (int P = 0; P < N_aux; ++P) {
            for (int Q = 0; Q <= P; ++Q) {
                V_aux(P, Q) = V_aux(Q, P) = Integrals::computeERI2(mol.auxiliaryBasisSet[P], mol.auxiliaryBasisSet[Q]);
            }
        }
        V_aux += Eigen::MatrixXf::Identity(N_aux, N_aux) * 1e-6f;
        V_aux_inv = V_aux.inverse();
    }

    for (int iter = 0; iter < maxIterations; ++iter) {
        mol.lastIterationCount = iter + 1;
        Eigen::MatrixXf P_total = mol.densityMatrixAlpha + mol.densityMatrixBeta;

        Eigen::MatrixXf J_mat = Eigen::MatrixXf::Zero(N, N);
        Eigen::MatrixXf K_a = Eigen::MatrixXf::Zero(N, N);
        Eigen::MatrixXf K_b = Eigen::MatrixXf::Zero(N, N);
        Eigen::MatrixXf V_xc_a = Eigen::MatrixXf::Zero(N, N);
        Eigen::MatrixXf V_xc_b = Eigen::MatrixXf::Zero(N, N);
        float E_xc_total = 0.0f;

        if (config.useRI && N_aux > 0) {
            Eigen::VectorXf X_vec = Eigen::VectorXf::Zero(N_aux);
            for (int P = 0; P < N_aux; ++P) {
                for (int k = 0; k < N; ++k)
                    for (int l = 0; l < N; ++l)
                        if (std::abs(P_total(k, l)) > 1e-8f)
                            X_vec(P) += P_total(k, l) * Integrals::computeERI3(mol.basisSet[k], mol.basisSet[l], mol.auxiliaryBasisSet[P]);
            }
            Eigen::VectorXf C_vec = V_aux_inv * X_vec;
            for (int i = 0; i < N; ++i)
                for (int j = 0; j <= i; ++j) {
                    float sum = 0.0f;
                    for (int Q = 0; Q < N_aux; ++Q) sum += C_vec(Q) * Integrals::computeERI3(mol.basisSet[i], mol.basisSet[j], mol.auxiliaryBasisSet[Q]);
                    J_mat(i, j) = J_mat(j, i) = sum;
                }
        }

        if (!config.useRI || config.theory == TheoryType::HF) {
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j <= i; ++j) {
                    if (config.useSchwarz && mol.schwarzBounds(i, j) < 1e-7f) continue;
                    for (int k = 0; k < N; ++k) {
                        for (int l = 0; l < N; ++l) {
                            if (config.useSchwarz && mol.schwarzBounds(i, j) * mol.schwarzBounds(k, l) < 1e-7f) continue;
                            if (!config.useRI) {
                                float eri = Integrals::computeERI(mol.basisSet[i], mol.basisSet[j], mol.basisSet[k], mol.basisSet[l]);
                                J_mat(i, j) += P_total(k, l) * eri;
                            }
                            if (config.theory == TheoryType::HF) {
                                if (config.useSchwarz && mol.schwarzBounds(i, k) * mol.schwarzBounds(j, l) < 1e-7f) continue;
                                float eri_ex = Integrals::computeERI(mol.basisSet[i], mol.basisSet[k], mol.basisSet[j], mol.basisSet[l]);
                                K_a(i, j) -= mol.densityMatrixAlpha(k, l) * eri_ex;
                                K_b(i, j) -= mol.densityMatrixBeta(k, l) * eri_ex;
                            }
                        }
                    }
                    J_mat(j, i) = J_mat(i, j); K_a(j, i) = K_a(i, j); K_b(j, i) = K_b(i, j);
                }
            }
        }

        if (config.theory == TheoryType::DFT) {
            std::vector<float> phi(N);
            for (const auto& pt : mol.integrationGrid) {
                for (int i = 0; i < N; ++i) phi[i] = evaluateBasisFunction(mol.basisSet[i], pt.position);
                float rho_a = 0, rho_b = 0;
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j < N; ++j) {
                        rho_a += mol.densityMatrixAlpha(i, j) * phi[i] * phi[j];
                        rho_b += mol.densityMatrixBeta(i, j) * phi[i] * phi[j];
                    }
                float v_xa = Integrals::evaluateSlaterExchange(rho_a);
                float v_xb = Integrals::evaluateSlaterExchange(rho_b);
                float v_c = Integrals::evaluateVWNCorrelation(rho_a + rho_b);
                float w = pt.weight;
                for (int i = 0; i < N; ++i)
                    for (int j = 0; j <= i; ++j) {
                        float val_a = w * (v_xa + v_c) * phi[i] * phi[j];
                        float val_b = w * (v_xb + v_c) * phi[i] * phi[j];
                        V_xc_a(i, j) = V_xc_a(j, i) = V_xc_a(i, j) + val_a;
                        V_xc_b(i, j) = V_xc_b(j, i) = V_xc_b(i, j) + val_b;
                    }
                E_xc_total += w * (0.75f * v_xa * rho_a + 0.75f * v_xb * rho_b + v_c * (rho_a + rho_b));
            }
        }

        Eigen::MatrixXf Fa = Hcore + J_mat + K_a + V_xc_a;
        Eigen::MatrixXf Fb = Hcore + J_mat + K_b + V_xc_b;

        auto apply_accelerator = [&](Eigen::MatrixXf& F, Eigen::MatrixXf& P, 
                                    std::deque<Eigen::MatrixXf>& fHist, std::deque<Eigen::MatrixXf>& eHist) {
            Eigen::MatrixXf err = X.transpose() * (F * P * S - S * P * F) * X;
            fHist.push_back(F);
            eHist.push_back(err);
            if (fHist.size() > (size_t)config.diisMaxHistory) {
                fHist.pop_front(); eHist.pop_front();
            }
            if (config.useDIIS) applyDIIS(fHist, eHist, F);
        };

        apply_accelerator(Fa, mol.densityMatrixAlpha, mol.fockHistoryAlpha, mol.errorHistoryAlpha);
        apply_accelerator(Fb, mol.densityMatrixBeta, mol.fockHistoryBeta, mol.errorHistoryBeta);

        auto solve_spin = [&](const Eigen::MatrixXf& F, int occCount, 
                             Eigen::MatrixXf& C_out, Eigen::MatrixXf& P_out, std::vector<float>& E_out,
                             size_t historySize) {
            Eigen::MatrixXf F_prime = X.transpose() * F * X;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(F_prime);
            C_out = X * es.eigenvectors();
            E_out.clear();
            for (int i = 0; i < N; ++i) E_out.push_back(es.eigenvalues()[i] * HARTREE_TO_EV);
            Eigen::MatrixXf P_new = Eigen::MatrixXf::Zero(N, N);
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    for (int m = 0; m < occCount; ++m)
                        P_new(i, j) += C_out(i, m) * C_out(j, m);
            
            // Fixed error: logic for damping vs full step
            if (!config.useDIIS || historySize < 2) {
                P_out = 0.5f * P_new + 0.5f * P_out;
            } else {
                P_out = P_new;
            }
        };

        solve_spin(Fa, mol.numAlpha, mol.coefficientMatrixAlpha, mol.densityMatrixAlpha, mol.orbitalEnergiesAlpha, mol.fockHistoryAlpha.size());
        solve_spin(Fb, mol.numBeta, mol.coefficientMatrixBeta, mol.densityMatrixBeta, mol.orbitalEnergiesBeta, mol.fockHistoryBeta.size());

        float energy = 0.0f;
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j) {
                energy += (mol.densityMatrixAlpha(i, j) + mol.densityMatrixBeta(i, j)) * Hcore(i, j);
                energy += 0.5f * (mol.densityMatrixAlpha(i, j) + mol.densityMatrixBeta(i, j)) * J_mat(i, j);
            }
        
        if (config.theory == TheoryType::HF) {
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    energy += 0.5f * (mol.densityMatrixAlpha(i, j) * K_a(i, j) + mol.densityMatrixBeta(i, j) * K_b(i, j));
        } else energy += E_xc_total;

        float deltaE = std::abs(energy - prevEnergy);
        mol.lastDeltaE = deltaE;
        mol.electronicEnergy = energy;
        mol.totalEnergy = mol.nuclearEnergy + mol.electronicEnergy;

        if (deltaE < tolerance && iter > 1) {
            mol.isConverged = true;
            return;
        }
        prevEnergy = energy;
    }
}

} // namespace Solver