#include "Solver.hpp"
#include "Integrals.hpp"
#include <algorithm>
#include <vector>

namespace Solver {

float getVSIP(const BasisFunction& bf) {
    int Z = bf.atomIndex; // This is actually mapped from the atom
    // For this implementation, we check the number of primitives or name to infer shell
    // In a production engine, this would be a lookup table in the BasisSet class
    if (bf.primitives[0].alpha > 70.0f) return -10.0f; // Core 1s (Simplified deep energy)
    
    if (bf.type == ShellType::S) {
        return (bf.primitives.size() == 3 && bf.primitives[0].alpha < 5.0f) ? VSIP::H_1s : VSIP::C_2s;
    }
    return VSIP::C_2p;
}

void solveEHT(Molecule& mol) {
    // 1. Ensure Integrals are up to date
    Integrals::computeStaticMatrices(mol);
    
    int N = (int)mol.basisSet.size();
    if (N == 0) return;

    Eigen::MatrixXf H = Eigen::MatrixXf::Zero(N, N);
    const auto& S = mol.overlapMatrix;

    // 2. Build Hamiltonian (H) Matrix
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            if (i == j) {
                H(i, i) = getVSIP(mol.basisSet[i]);
            } else {
                // Wolfsberg-Helmholz Formula: Hij = 0.5 * K * Sij * (Hii + Hjj)
                float Hii = getVSIP(mol.basisSet[i]);
                float Hjj = getVSIP(mol.basisSet[j]);
                H(i, j) = 0.5f * K_WH * S(i, j) * (Hii + Hjj);
            }
        }
    }

    // 3. Solve Generalized Eigenvalue Problem: HC = SCE
    // This finds the MO coefficients (C) and MO energies (E)
    Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXf> es(H, S);
    
    if (es.info() != Eigen::Success) return;

    mol.coefficientMatrix = es.eigenvectors();
    Eigen::VectorXf energies = es.eigenvalues();

    // 4. Build Density Matrix (P)
    // P_uv = sum_{i=occupied} n_i * C_ui * C_vi
    // We assume a closed-shell system (2 electrons per orbital)
    mol.densityMatrix = Eigen::MatrixXf::Zero(N, N);
    int numElectrons = mol.getTotalElectrons();
    int occupiedOrbitals = (numElectrons + 1) / 2; // Simple integer division for pairs

    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            float p_ij = 0.0f;
            for (int m = 0; m < occupiedOrbitals; ++m) {
                // For the last orbital in an odd-electron system, use 1.0 filling
                float occupation = (m == occupiedOrbitals - 1 && numElectrons % 2 != 0) ? 1.0f : 2.0f;
                p_ij += occupation * mol.coefficientMatrix(i, m) * mol.coefficientMatrix(j, m);
            }
            mol.densityMatrix(i, j) = p_ij;
        }
    }
}

} // namespace Solver