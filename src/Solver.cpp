#include "Solver.hpp"
#include "Integrals.hpp"
#include <iostream>
#include <algorithm>

namespace Solver {

// --- Helper Functions ---

float getVSIP(const Molecule& mol, const BasisFunction& bf) {
    // Get atomic context for the basis function
    int z = mol.atoms[bf.atomIndex].atomicNumber;
    ShellType type = bf.type;
    float alpha = bf.primitives[0].alpha;

    // 1. Hydrogen
    if (z == 1) return VSIP::H_1s;

    // 2. Carbon / Oxygen
    if (z == 6 || z == 8) {
        // Distinguish 1s core from 2s/2p valence
        if (alpha > 50.0f) return -11.0f; 
        return (type == ShellType::S) ? VSIP::C_2s : VSIP::C_2p;
    }

    // 3. Krypton (Z=36)
    if (z == 36) {
        if (alpha > 2000.0f) return -70.0f; // Kr 1s
        if (alpha > 500.0f)  return -25.0f; // Kr 2s/2p
        if (alpha > 100.0f)  return -12.0f; // Kr 3s/3p
        
        // 3d Orbitals: Crucial for the "Donut/Clover" shapes
        if (type >= ShellType::Dxy && type <= ShellType::Dz2) {
            return -3.50f; 
        }

        // 4s / 4p Valence
        return (type == ShellType::S) ? -1.01f : -0.52f;
    }

    return -0.5f; // Default fallback
}

Eigen::MatrixXf computeOrthogonalizer(const Eigen::MatrixXf& S) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(S);
    
    // Canonical Orthogonalization: S^-1/2
    Eigen::VectorXf invSqrtEv = es.eigenvalues().unaryExpr([](float x) {
        return (x > 1e-6f) ? 1.0f / std::sqrt(x) : 0.0f;
    });
    
    return es.eigenvectors() * invSqrtEv.asDiagonal() * es.eigenvectors().transpose();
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
            if (i == j) {
                H(i, i) = Hii;
            } else {
                // Wolfsberg-Helmholz Formula
                H(i, j) = 0.5f * K_WH * mol.overlapMatrix(i, j) * (Hii + Hjj);
            }
        }
    }

    // Solve Generalized Eigenvalue Problem: H*C = S*C*E
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXf> es(H, mol.overlapMatrix);
    mol.coefficientMatrix = es.eigenvectors();
    
    // Build initial density matrix
    mol.densityMatrix = Eigen::MatrixXf::Zero(N, N);
    int numElec = mol.getTotalElectrons();
    int occ = (numElec + 1) / 2;
    
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int m = 0; m < occ; ++m) {
                float n = (m == occ - 1 && numElec % 2 != 0) ? 1.0f : 2.0f;
                mol.densityMatrix(i, j) += n * mol.coefficientMatrix(i, m) * mol.coefficientMatrix(j, m);
            }
        }
    }
}

void solveRHF(Molecule& mol, int maxIterations, float tolerance) {
    // 1. Seed with EHT if density is empty
    if (mol.densityMatrix.norm() < 1e-3) solveEHT(mol);

    Eigen::MatrixXf T, V;
    Integrals::computeOneElectronMatrices(mol, T, V);
    Eigen::MatrixXf Hcore = T + V;
    Eigen::MatrixXf S = mol.overlapMatrix;
    Eigen::MatrixXf X = computeOrthogonalizer(S);
    
    int N = (int)mol.basisSet.size();
    int numElec = mol.getTotalElectrons();
    int occ = (numElec + 1) / 2;
    float prevEnergy = 0.0f;

    mol.isRHFConverged = false;

    for (int iter = 0; iter < maxIterations; ++iter) {
        mol.lastIterationCount = iter + 1;
        Eigen::MatrixXf G = Eigen::MatrixXf::Zero(N, N);
        
        // 2. Build Fock Matrix G(P)
        // (Uses the upgraded analytic ERIs from Integrals.cpp)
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

        // 3. Calculate Electronic Energy
        float energy = 0.0f;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                energy += 0.5f * mol.densityMatrix(i, j) * (Hcore(i, j) + F(i, j));
            }
        }

        // 4. Form New Density Matrix
        Eigen::MatrixXf P_new = Eigen::MatrixXf::Zero(N, N);
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                for (int m = 0; m < occ; ++m) {
                    float n = (m == occ - 1 && numElec % 2 != 0) ? 1.0f : 2.0f;
                    P_new(i, j) += n * C(i, m) * C(j, m);
                }
            }
        }

        float deltaE = std::abs(energy - prevEnergy);
        mol.lastDeltaE = deltaE;
        
        // 5. Update State with Damping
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