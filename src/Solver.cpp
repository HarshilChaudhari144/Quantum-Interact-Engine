#include "Solver.hpp"
#include "Integrals.hpp"
#include <iostream>
#include <algorithm>
#include <random>

namespace Solver {

static constexpr float HARTREE_TO_EV = 27.2114f;

// --- Helper Functions ---

// Returns the Valence State Ionization Potential (VSIP) in Hartrees
float getVSIP(const Molecule& mol, const BasisFunction& bf) {
    int z = mol.atoms[bf.atomIndex].atomicNumber;
    ShellType type = bf.type;
    float alpha = bf.primitives[0].alpha;

    if (z == 1) return -0.500f; // H 1s (~ -13.6 eV)
    
    if (z == 6) { // Carbon
        if (alpha > 50.0f) return -10.500f; // C 1s Core (~ -285 eV)
        return (type == ShellType::S) ? -0.703f : -0.433f; // C 2s, 2p
    }
    
    if (z == 8) { // Oxygen
        if (alpha > 50.0f) return -20.000f; // O 1s Core (~ -544 eV)
        return (type == ShellType::S) ? -1.187f : -0.583f; // O 2s, 2p
    }
    
    if (z == 36) { // Krypton
        if (alpha > 2000.0f) return -526.0f; // Kr 1s Core (~ -14.3 keV)
        if (alpha > 500.0f)  return -70.0f;  // Kr 2s/2p approx
        if (alpha > 100.0f)  return -10.0f;  // Kr 3s/3p approx
        if (type >= ShellType::Dxx && type <= ShellType::Dyz) return -3.50f; // Kr 3d
        return (type == ShellType::S) ? -1.01f : -0.52f; // Kr 4s, 4p
    }
    
    return -0.5f; // Fallback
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

    // Capture Energies in eV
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
    
    // Assign electrons to Alpha and Beta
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
        // Break Spin Symmetry: slightly perturb the Beta density to allow unrestricted convergence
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

        // 2. Build Fock Matrices (Pople-Nesbet Equations)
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
        auto solve_spin = [&](const Eigen::MatrixXf& F, int occCount, 
                             Eigen::MatrixXf& C_out, Eigen::MatrixXf& P_out, 
                             std::vector<float>& E_out) {
            Eigen::MatrixXf F_prime = X.transpose() * F * X;
            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXf> es(F_prime);
            C_out = X * es.eigenvectors();
            
            // Capture Energies in eV
            E_out.clear();
            for (int i = 0; i < N; ++i) {
                E_out.push_back(es.eigenvalues()[i] * HARTREE_TO_EV);
            }

            Eigen::MatrixXf P_new = Eigen::MatrixXf::Zero(N, N);
            for (int i = 0; i < N; ++i)
                for (int j = 0; j < N; ++j)
                    for (int m = 0; m < occCount; ++m)
                        P_new(i, j) += C_out(i, m) * C_out(j, m);
            
            // Simple Density Mixing (Damping) to stabilize convergence
            P_out = 0.5f * P_new + 0.5f * P_out;
        };

        // Call for Alpha
        solve_spin(Fa, mol.numAlpha, mol.coefficientMatrixAlpha, mol.densityMatrixAlpha, mol.orbitalEnergiesAlpha);
        
        // Call for Beta
        solve_spin(Fb, mol.numBeta, mol.coefficientMatrixBeta, mol.densityMatrixBeta, mol.orbitalEnergiesBeta);

        // 4. Calculate UHF Total Electronic Energy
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

        // Convergence check (iter > 1 ensures we don't false-flag on the first damped step)
        if (deltaE < tolerance && iter > 1) {
            mol.isConverged = true;
            return;
        }
        prevEnergy = energy;
    }
}

} // namespace Solver