#ifndef SOLVER_HPP
#define SOLVER_HPP

#include "Physics.hpp"
#include <Eigen/Eigenvalues>

namespace Solver {
    // Phase 1: Fast/Stable approximation (Updated for UHF initialization)
    void solveEHT(Molecule& mol);

    // Phase 3: High-Accuracy Iterative Solver (Upgraded to UHF)
    void solveUHF(Molecule& mol, int maxIterations = 40, float tolerance = 1e-6f);

    // Helper for Matrix Orthogonalization (S^-1/2)
    Eigen::MatrixXf computeOrthogonalizer(const Eigen::MatrixXf& S);

    // Physical Constants
    struct VSIP {
        static constexpr float H_1s = -0.500f;
        static constexpr float C_2s = -0.786f;
        static constexpr float C_2p = -0.419f;
    };
    static constexpr float K_WH = 1.75f;
}

#endif