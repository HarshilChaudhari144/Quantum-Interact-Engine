#include "Solver.hpp"
#include "Integrals.hpp"
#include <iostream>
#include <algorithm>

namespace Solver {

// --- Helper Functions ---

float getVSIP(const BasisFunction& bf) {
    if (bf.primitives[0].alpha > 70.0f) return -10.0f; // Core
    if (bf.type == ShellType::S) {
        return (bf.primitives[0].alpha < 5.0f) ? VSIP::H_1s : VSIP::C_2s;
    }
    return VSIP::C_2p; // P-shell
}

Eigen::MatrixXf computeOrthogonalizer(const Eigen::MatrixXf& S) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(S);
    // X = U * s^-1/2 * U^T
    return es.eigenvectors() * es.eigenvalues().cwiseInverse().cwiseSqrt().asDiagonal() * es.eigenvectors().transpose();
}

void solveEHT(Molecule& mol) {
    Eigen::MatrixXf T, V;
    Integrals::computeOneElectronMatrices(mol, T, V);
    
    int N = (int)mol.basisSet.size();
    if (N == 0) return;

    Eigen::MatrixXf H = Eigen::MatrixXf::Zero(N, N);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float Hii = getVSIP(mol.basisSet[i]);
            float Hjj = getVSIP(mol.basisSet[j]);
            if (i == j) H(i, i) = Hii;
            else H(i, j) = 0.5f * K_WH * mol.overlapMatrix(i, j) * (Hii + Hjj);
        }
    }

    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXf> es(H, mol.overlapMatrix);
    mol.coefficientMatrix = es.eigenvectors();
    
    // Build initial Density P
    mol.densityMatrix = Eigen::MatrixXf::Zero(N, N);
    int occ = (mol.getTotalElectrons() + 1) / 2;
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int m = 0; m < occ; ++m) {
                float n = (m == occ - 1 && mol.getTotalElectrons() % 2 != 0) ? 1.0f : 2.0f;
                mol.densityMatrix(i, j) += n * mol.coefficientMatrix(i, m) * mol.coefficientMatrix(j, m);
            }
        }
    }
}

// --- Restricted Hartree-Fock Solver ---

void solveRHF(Molecule& mol, int maxIterations, float tolerance) {
    if (mol.densityMatrix.norm() < 1e-3) solveEHT(mol);

    Eigen::MatrixXf T, V;
    Integrals::computeOneElectronMatrices(mol, T, V);
    Eigen::MatrixXf Hcore = T + V;
    Eigen::MatrixXf S = mol.overlapMatrix;
    Eigen::MatrixXf X = computeOrthogonalizer(S);
    
    int N = (int)mol.basisSet.size();
    int occ = (mol.getTotalElectrons() + 1) / 2;
    float prevEnergy = 0.0f;

    mol.isRHFConverged = false;

    for (int iter = 0; iter < maxIterations; ++iter) {
        mol.lastIterationCount = iter + 1;
        Eigen::MatrixXf G = Eigen::MatrixXf::Zero(N, N);
        
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k < N; ++k) {
                    for (int l = 0; l <= k; ++l) {
                        float eri_direct = Integrals::computeERI(mol.basisSet[i], mol.basisSet[j], mol.basisSet[k], mol.basisSet[l]);
                        float eri_exchange = Integrals::computeERI(mol.basisSet[i], mol.basisSet[k], mol.basisSet[j], mol.basisSet[l]);
                        float P_kl = mol.densityMatrix(k, l);
                        if (k != l) P_kl *= 2.0f;
                        G(i, j) += P_kl * (eri_direct - 0.5f * eri_exchange);
                    }
                }
                G(j, i) = G(i, j);
            }
        }

        Eigen::MatrixXf F = Hcore + G;
        Eigen::MatrixXf F_prime = X.transpose() * F * X;
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(F_prime);
        Eigen::MatrixXf C = X * es.eigenvectors();

        float energy = 0.0f;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                energy += 0.5f * mol.densityMatrix(i, j) * (Hcore(i, j) + F(i, j));
            }
        }

        Eigen::MatrixXf P_new = Eigen::MatrixXf::Zero(N, N);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                for (int m = 0; m < occ; ++m) {
                    float n = (m == occ - 1 && mol.getTotalElectrons() % 2 != 0) ? 1.0f : 2.0f;
                    P_new(i, j) += n * C(i, m) * C(j, m);
                }
            }
        }

        float deltaE = std::abs(energy - prevEnergy);
        mol.lastDeltaE = deltaE;
        
        // Console "Heartbeat"
        if (iter % 10 == 0) {
            std::cout << "[SCF] Iter: " << iter << " | Energy: " << energy << " | Delta: " << deltaE << std::endl;
        }

        mol.densityMatrix = 0.5f * P_new + 0.5f * mol.densityMatrix;
        mol.coefficientMatrix = C;
        mol.electronicEnergy = energy;
        mol.totalEnergy = mol.nuclearEnergy + mol.electronicEnergy;

        if (deltaE < tolerance && iter > 1) {
            mol.isRHFConverged = true;
            return;
        }
        prevEnergy = energy;
    }
}
} // namespace Solver