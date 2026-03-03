#include "Physics.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Helper to calculate the normalization constant for a specific primitive Gaussian.
// This ensures <phi|phi> = 1 for the primitive before contraction.
static float calculatePrimitiveNorm(float alpha, ShellType type) {
    // Basic S-orbital normalization: (2*alpha/pi)^(3/4)
    float sNorm = std::pow(2.0f * alpha / (float)M_PI, 0.75f);
    
    // Adjust based on angular momentum (l)
    switch (type) {
        case ShellType::S:
            return sNorm;
        case ShellType::Px:
        case ShellType::Py:
        case ShellType::Pz:
            // P-orbitals (l=1): Multiply by sqrt(4*alpha)
            return sNorm * std::sqrt(4.0f * alpha);
        case ShellType::Dxy:
        case ShellType::Dyz:
        case ShellType::Dzx:
            // D-orbitals (l=2): Multiply by (4*alpha)
            return sNorm * (4.0f * alpha);
        case ShellType::Dx2y2:
        case ShellType::Dz2:
            // Cartesian D-orbitals with l=2 components require 1/sqrt(3) scaling
            return sNorm * (4.0f * alpha) / std::sqrt(3.0f);
        default:
            return sNorm;
    }
}

void Molecule::addAtom(std::string element, simd_float3 pos) {
    int z = 0;
    if (element == "H")  z = 1;
    else if (element == "C") z = 6;
    else if (element == "O") z = 8;
    else if (element == "Kr") z = 36;
    
    atoms.push_back({element, pos, z});
    
    geometryVersion++;
    isConverged = false; 
    
    buildBasisSet();
    assignElectrons(0, 1); 
    calculateNuclearRepulsion();
}

void Molecule::updateAtomPosition(int index, simd_float3 newPos) {
    if (index >= 0 && index < (int)atoms.size()) {
        atoms[index].position = newPos;
        geometryVersion++;
        isConverged = false;
        
        for (auto& bf : basisSet) {
            if (bf.atomIndex == index) {
                bf.center = newPos;
            }
        }
        calculateNuclearRepulsion();
    }
}

void Molecule::assignElectrons(int charge, int multiplicity) {
    int totalElectrons = getTotalElectrons() - charge;
    numAlpha = (totalElectrons + multiplicity - 1) / 2;
    numBeta = totalElectrons - numAlpha;
}

void Molecule::buildBasisSet() {
    basisSet.clear();
    for (int i = 0; i < (int)atoms.size(); ++i) {
        addSTO3G(atoms[i].atomicNumber, atoms[i].position, i);
    }

    long N = (long)basisSet.size();
    if (N > 0) {
        densityMatrixAlpha = Eigen::MatrixXf::Zero(N, N);
        coefficientMatrixAlpha = Eigen::MatrixXf::Identity(N, N);
        densityMatrixBeta = Eigen::MatrixXf::Zero(N, N);
        coefficientMatrixBeta = Eigen::MatrixXf::Identity(N, N);
        overlapMatrix = Eigen::MatrixXf::Identity(N, N);
    }
}

void Molecule::calculateNuclearRepulsion() {
    float energy = 0.0f;
    for (size_t i = 0; i < atoms.size(); ++i) {
        for (size_t j = i + 1; j < atoms.size(); ++j) {
            simd_float3 diff = atoms[i].position - atoms[j].position;
            float dist = simd_length(diff);
            if (dist > 1e-6f) {
                energy += (float)(atoms[i].atomicNumber * atoms[j].atomicNumber) / dist;
            }
        }
    }
    nuclearEnergy = energy;
    totalEnergy = nuclearEnergy + electronicEnergy;
}

void Molecule::addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx) {
    auto add_shell = [&](ShellType type, std::vector<GaussianPrimitive> prims) {
        // Pre-normalize the contraction coefficients
        for (auto& p : prims) {
            p.d *= calculatePrimitiveNorm(p.alpha, type);
        }

        BasisFunction bf;
        bf.center = pos;
        bf.atomIndex = atomIdx;
        bf.type = type;
        bf.primitives = prims;
        basisSet.push_back(bf);
    };

    if (atomicNumber == 1) {
        add_shell(ShellType::S, {{3.42525f, 0.15433f}, {0.62391f, 0.53533f}, {0.16886f, 0.44463f}});
    } 
    else if (atomicNumber == 6 || atomicNumber == 8) {
        float s1_alpha = (atomicNumber == 6) ? 71.6168f : 130.7093f;
        float s2_alpha = (atomicNumber == 6) ? 3.42525f : 5.03315f;
        
        add_shell(ShellType::S, {{s1_alpha, 0.15433f}, {s1_alpha*0.18f, 0.53533f}, {s1_alpha*0.045f, 0.44463f}});
        add_shell(ShellType::S, {{s2_alpha, -0.09996f}, {s2_alpha*0.18f, 0.39951f}, {s2_alpha*0.045f, 0.73603f}});
        
        std::vector<GaussianPrimitive> pPrims = {{s2_alpha, 0.15591f}, {s2_alpha*0.18f, 0.60768f}, {s2_alpha*0.045f, 0.39195f}};
        add_shell(ShellType::Px, pPrims);
        add_shell(ShellType::Py, pPrims);
        add_shell(ShellType::Pz, pPrims);
    }
    else if (atomicNumber == 36) {
        float a1s = 2600.0f, a2sp = 550.0f, a3sp = 120.0f, a3d = 52.0f, a4sp = 3.8f;
        add_shell(ShellType::S, {{a1s, 0.15f}, {a1s*0.25f, 0.53f}, {a1s*0.08f, 0.44f}});
        add_shell(ShellType::S, {{a2sp, -0.10f}, {a2sp*0.25f, 0.40f}, {a2sp*0.08f, 0.73f}});
        
        std::vector<GaussianPrimitive> p2Prims = {{a2sp, 0.15f}, {a2sp*0.25f, 0.60f}, {a2sp*0.08f, 0.39f}};
        add_shell(ShellType::Px, p2Prims); add_shell(ShellType::Py, p2Prims); add_shell(ShellType::Pz, p2Prims);

        add_shell(ShellType::S, {{a3sp, -0.15f}, {a3sp*0.25f, 0.45f}, {a3sp*0.08f, 0.80f}});
        std::vector<GaussianPrimitive> p3Prims = {{a3sp, 0.20f}, {a3sp*0.25f, 0.65f}, {a3sp*0.08f, 0.45f}};
        add_shell(ShellType::Px, p3Prims); add_shell(ShellType::Py, p3Prims); add_shell(ShellType::Pz, p3Prims);
        
        std::vector<GaussianPrimitive> d3Prims = {{a3d, 0.31f}, {a3d*0.25f, 0.58f}, {a3d*0.08f, 0.21f}};
        for(int i=4; i<=8; i++) add_shell(static_cast<ShellType>(i), d3Prims);
        
        add_shell(ShellType::S, {{a4sp, -0.20f}, {a4sp*0.25f, 0.50f}, {a4sp*0.08f, 0.85f}});
        std::vector<GaussianPrimitive> p4Prims = {{a4sp, 0.25f}, {a4sp*0.25f, 0.70f}, {a4sp*0.08f, 0.55f}};
        add_shell(ShellType::Px, p4Prims); add_shell(ShellType::Py, p4Prims); add_shell(ShellType::Pz, p4Prims);
    }
}

std::vector<GPUBasisFunction> Molecule::getGPUBasisData() const {
    std::vector<GPUBasisFunction> data;
    for (const auto& bf : basisSet) {
        GPUBasisFunction gbf;
        gbf.center = simd_make_float4(bf.center.x, bf.center.y, bf.center.z, (float)bf.type);
        gbf.alphas = simd_make_float4(bf.primitives[0].alpha, bf.primitives[1].alpha, bf.primitives[2].alpha, 0.0f);
        gbf.coeffs = simd_make_float4(bf.primitives[0].d, bf.primitives[1].d, bf.primitives[2].d, 0.0f);
        data.push_back(gbf);
    }
    return data;
}

int Molecule::getTotalElectrons() const {
    int total = 0;
    for (const auto& a : atoms) total += a.atomicNumber;
    return total;
}