#ifndef SOLVER_HPP
#define SOLVER_HPP

#include "Physics.hpp"
#include <Eigen/Eigenvalues>

namespace Solver {
    // Solves the electronic structure using Extended Hückel Theory (EHT)
    // Updates mol.coefficientMatrix and mol.densityMatrix
    void solveEHT(Molecule& mol);

    // Physical Constants (Valence State Ionization Potentials in Hartrees)
    // These values determine the "energy levels" of the starting atomic orbitals
    struct VSIP {
        static constexpr float H_1s = -0.500f;   // -13.6 eV
        static constexpr float C_2s = -0.786f;   // -21.4 eV
        static constexpr float C_2p = -0.419f;   // -11.4 eV
    };

    // Wolfsberg-Helmholz constant (Standard empirical value)
    static constexpr float K_WH = 1.75f;
}

#endif