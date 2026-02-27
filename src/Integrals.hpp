#ifndef INTEGRALS_HPP
#define INTEGRALS_HPP

#include "Physics.hpp"

namespace Integrals {
    // Fills the Overlap (S), Kinetic (T), and Hamiltonian (H) matrices
    // for the provided molecule using analytical Gaussian integration.
    void computeStaticMatrices(Molecule& mol);

    // Mathematical Helpers for Primitive Gaussians
    float overlapPrimitive(const BasisFunction& a, int primA, 
                           const BasisFunction& b, int primB);
    
    float kineticPrimitive(const BasisFunction& a, int primA, 
                           const BasisFunction& b, int primB);

    // Normalization constant for a Gaussian primitive
    float normalization(float alpha, ShellType type);
}

#endif