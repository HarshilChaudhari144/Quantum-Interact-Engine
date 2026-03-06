// Solver.hpp
#ifndef SOLVER_HPP
#define SOLVER_HPP

#include "Physics.hpp"
#include <Eigen/Eigenvalues>

namespace Solver {
    
    struct Config {
        TheoryType theory = TheoryType::HF;
        bool useSchwarz = true;
        bool useRI = true;
        
        // --- NEW: Convergence Acceleration ---
        bool useDIIS = true;
        int diisMaxHistory = 8; // Depth of the DIIS subspace
    };

    void solveEHT(Molecule& mol);
    void solveUHF(Molecule& mol, const Config& config = Config(), int maxIterations = 40, float tolerance = 1e-6f);

    // DIIS calculation logic: extrapolatedF = Sum(c_i * F_i)
    // Returns true if extrapolation was successful
    bool applyDIIS(std::deque<Eigen::MatrixXf>& fHistory, 
                   std::deque<Eigen::MatrixXf>& eHistory, 
                   Eigen::MatrixXf& extrapolatedF);

    Eigen::MatrixXf computeOrthogonalizer(const Eigen::MatrixXf& S);

    struct VSIP {
        static constexpr float H_1s = -0.500f;
        static constexpr float C_2s = -0.786f;
        static constexpr float C_2p = -0.419f;
    };
    static constexpr float K_WH = 1.75f;
}

#endif