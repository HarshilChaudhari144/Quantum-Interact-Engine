#include "Physics.hpp"
#include <iostream>
#include <cmath>

void Molecule::addAtom(std::string element, simd_float3 pos) {
    int z = (element == "H") ? 1 : (element == "C" ? 6 : (element == "O" ? 8 : 0));
    atoms.push_back({element, pos, z});
    
    geometryVersion++;
    isRHFConverged = false; // Reset convergence state
    
    buildBasisSet();
    calculateNuclearRepulsion();
}

void Molecule::updateAtomPosition(int index, simd_float3 newPos) {
    if (index >= 0 && index < atoms.size()) {
        atoms[index].position = newPos;
        geometryVersion++;
        isRHFConverged = false;
        
        // Sync basis set positions
        for (auto& bf : basisSet) {
            if (bf.atomIndex == index) {
                bf.center = newPos;
            }
        }
        calculateNuclearRepulsion();
    }
}

void Molecule::buildBasisSet() {
    basisSet.clear();
    for (int i = 0; i < atoms.size(); ++i) {
        addSTO3G(atoms[i].atomicNumber, atoms[i].position, i);
    }

    long N = basisSet.size();
    if (N > 0) {
        densityMatrix = Eigen::MatrixXf::Zero(N, N);
        coefficientMatrix = Eigen::MatrixXf::Identity(N, N);
        overlapMatrix = Eigen::MatrixXf::Identity(N, N);
    }
}

void Molecule::calculateNuclearRepulsion() {
    float energy = 0.0f;
    // Vnn = sum_{A < B} (Za * Zb) / |Ra - Rb|
    for (size_t i = 0; i < atoms.size(); ++i) {
        for (size_t j = i + 1; j < atoms.size(); ++j) {
            simd_float3 diff = atoms[i].position - atoms[j].position;
            float dist = simd_length(diff);
            
            if (dist > 1e-6f) { // Prevent division by zero
                energy += (float)(atoms[i].atomicNumber * atoms[j].atomicNumber) / dist;
            }
        }
    }
    nuclearEnergy = energy;
    totalEnergy = nuclearEnergy + electronicEnergy;
}

void Molecule::addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx) {
    // Current supported: H (1), C (6), O (8)
    if (atomicNumber == 1) {
        BasisFunction s1;
        s1.center = pos; s1.type = ShellType::S; s1.atomIndex = atomIdx;
        s1.primitives = {{3.42525f, 0.15433f}, {0.62391f, 0.53533f}, {0.16886f, 0.44463f}};
        basisSet.push_back(s1);
    } 
    else if (atomicNumber == 6 || atomicNumber == 8) {
        float s1_alpha = (atomicNumber == 6) ? 71.6168f : 130.7093f;
        float s2_alpha = (atomicNumber == 6) ? 3.42525f : 5.03315f;
        
        // 1s Core
        BasisFunction s1;
        s1.center = pos; s1.type = ShellType::S; s1.atomIndex = atomIdx;
        s1.primitives = {{s1_alpha, 0.15433f}, {s1_alpha*0.18f, 0.53533f}, {s1_alpha*0.045f, 0.44463f}};
        basisSet.push_back(s1);

        // 2s Valence
        BasisFunction s2;
        s2.center = pos; s2.type = ShellType::S; s2.atomIndex = atomIdx;
        s2.primitives = {{s2_alpha, -0.09996f}, {s2_alpha*0.18f, 0.39951f}, {s2_alpha*0.045f, 0.73603f}};
        basisSet.push_back(s2);

        // 2p Valence
        std::vector<GaussianPrimitive> pPrims = {{s2_alpha, 0.15591f}, {s2_alpha*0.18f, 0.60768f}, {s2_alpha*0.045f, 0.39195f}};
        for (int t = 1; t <= 3; ++t) {
            BasisFunction p;
            p.center = pos; p.atomIndex = atomIdx;
            p.type = static_cast<ShellType>(t);
            p.primitives = pPrims;
            basisSet.push_back(p);
        }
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