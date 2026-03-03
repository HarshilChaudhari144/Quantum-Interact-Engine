#include "Solver.hpp"
#include "Integrals.hpp"
#include <iostream>
#include <algorithm>
#include <random>

namespace Solver {

static constexpr float HARTREE_TO_EV = 27.2114f;

// --- Helper Functions ---

float getVSIP(const Molecule& mol, const BasisFunction& bf) {
    int z = mol.atoms[bf.atomIndex].atomicNumber;
    ShellType type = bf.type;
    float alpha = bf.primitives[0].alpha;

    if (z == 1) return VSIP::H_1s;
    if (z == 6 || z == 8) {
        if (alpha > 50.0f) return -11.0f; 
        return (type == ShellType::S) ? VSIP::C_2s : VSIP::C_2p;
    }
    if (z == 36) {
        if (alpha > 2000.0f) return -70.0f; 
        if (alpha > 500.0f)  return -25.0f; 
        if (alpha > 100.0f)  return -12.0f; 
        if (type >= ShellType::Dxy && type <= ShellType::Dz2) return -3.50f; 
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

    // --- NEW: Capture Energies ---
    mol.orbitalEnergiesAlpha.clear();
    mol.orbitalEnergiesBeta.clear();
    for (int i = 0; i < N; ++i) {
        float energyEV = es.eigenvalues()[i] * HARTREE_TO_EV;
        mol.orbitalEnergiesAlpha.push_back(energyEV);
        mol.orbitalEnergiesBeta.push_back(energyEV); // EHT spins are degenerate
    }
    
    // Split EHT density into Alpha and Beta
    mol.densityMatrixAlpha = Eigen::MatrixXf::Zero(N, N);
    mol.densityMatrixBeta = Eigen::MatrixXf::Zero(N, N);
    
    // Assign electrons to Alpha
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            for (int m = 0; m < mol.numAlpha; ++m) {
                mol.densityMatrixAlpha(i, j) += es.eigenvectors()(i, m) * es.eigenvectors()(j, m);
            }
            for (int m = 0; m < mol.numBeta; ++m) {
                mol.densityMatrixBeta(i, j) += es.eigenvectors()(i, m) * es.eigenvectors()(j, m);
            }
        }
    }
    mol.coefficientMatrixAlpha = es.eigenvectors();
    mol.coefficientMatrixBeta = es.eigenvectors();
}

void solveUHF(Molecule& mol, int maxIterations, float tolerance) {
    // 1. Seed with EHT if density is empty
    if (mol.densityMatrixAlpha.norm() < 1e-3) {
        solveEHT(mol);
        // Break Spin Symmetry: slightly perturb the Beta density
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

    for (int iter = 0; iter < maxIterations; ++iter) {
        mol.lastIterationCount = iter + 1;
        
        Eigen::MatrixXf Ga = Eigen::MatrixXf::Zero(N, N);
        Eigen::MatrixXf Gb = Eigen::MatrixXf::Zero(N, N);
        Eigen::MatrixXf P_total = mol.densityMatrixAlpha + mol.densityMatrixBeta;

        // 2. Build Fock Matrices (Pople-Nesbet)
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j <= i; ++j) {
                for (int k = 0; k < N; ++k) {
                    for (int l = 0; l < N; ++l) {
                        float eri_direct = Integrals::computeERI(mol.basisSet[i], mol.basisSet[j], mol.basisSet[k], mol.basisSet[l]);
                        float eri_exchange = Integrals::computeERI(mol.basisSet[i], mol.basisSet[k], mol.basisSet[j], mol.basisSet[l]);
                        
                        Ga(i, j) += P_total(k, l) * eri_direct - mol.densityMatrixAlpha(k, l) * eri_exchange;
                        Gb(i, j) += P_total(k, l) * eri_direct - mol.densityMatrixBeta(k, l) * eri_exchange;
                    }
                }
                Ga(j, i) = Ga(i, j);
                Gb(j, i) = Gb(i, j);
            }
        }

        Eigen::MatrixXf Fa = Hcore + Ga;
        Eigen::MatrixXf Fb = Hcore + Gb;

        // 3. Diagonalize both Alpha and Beta
        // --- FIXED LAMBDA SIGNATURE BELOW ---
        auto solve_spin = [&](const Eigen::MatrixXf& F, int occCount, 
                             Eigen::MatrixXf& C_out, Eigen::MatrixXf& P_out, 
                             std::vector<float>& E_out) { // Added E_out here
            Eigen::MatrixXf F_prime = X.transpose() * F * X;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(F_prime);
            C_out = X * es.eigenvectors();
            
            // Capture Energies
            E_out.clear();
            for (int i = 0; i < N; ++i) {
                E_out.push_back(es.eigenvalues()[i] * HARTREE_TO_EV);
            }

            Eigen::MatrixXf P_new = Eigen::MatrixXf::Zero(N, N);
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    for (int m = 0; m < occCount; ++m)
                        P_new(i, j) += C_out(i, m) * C_out(j, m);
            
            P_out = 0.5f * P_new + 0.5f * P_out;
        };

        // Call for Alpha
        solve_spin(Fa, mol.numAlpha, mol.coefficientMatrixAlpha, mol.densityMatrixAlpha, mol.orbitalEnergiesAlpha);
        
        // Call for Beta
        solve_spin(Fb, mol.numBeta, mol.coefficientMatrixBeta, mol.densityMatrixBeta, mol.orbitalEnergiesBeta);

        // 4. Calculate UHF Electronic Energy
        float energy = 0.0f;
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                energy += 0.5f * (mol.densityMatrixAlpha(i, j) * (Hcore(i, j) + Fa(i, j)) +
                                  mol.densityMatrixBeta(i, j) * (Hcore(i, j) + Fb(i, j)));
            }
        }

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