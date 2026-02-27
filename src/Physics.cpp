#include "Physics.hpp"
#include <iostream>

void Molecule::addAtom(std::string element, simd_float3 pos) {
    int z = (element == "H") ? 1 : (element == "C" ? 6 : 0);
    atoms.push_back({element, pos, z});
    geometryVersion++;
    buildBasisSet();
}

void Molecule::buildBasisSet() {
    basisSet.clear();
    for (int i = 0; i < atoms.size(); ++i) {
        addSTO3G(atoms[i].atomicNumber, atoms[i].position, i);
    }

    // Initialize Matrices to zero based on basis size (N x N)
    long N = basisSet.size();
    densityMatrix = Eigen::MatrixXf::Zero(N, N);
    coefficientMatrix = Eigen::MatrixXf::Identity(N, N);
    overlapMatrix = Eigen::MatrixXf::Identity(N, N);
}

void Molecule::addSTO3G(int atomicNumber, simd_float3 pos, int atomIdx) {
    if (atomicNumber == 1) { // Hydrogen
        // 1s Orbital
        BasisFunction s1;
        s1.center = pos; s1.type = ShellType::S; s1.atomIndex = atomIdx;
        s1.primitives = {{3.42525f, 0.15433f}, {0.62391f, 0.53533f}, {0.16886f, 0.44463f}};
        basisSet.push_back(s1);
    } 
    else if (atomicNumber == 6) { // Carbon
        // 1s Core
        BasisFunction s1;
        s1.center = pos; s1.type = ShellType::S; s1.atomIndex = atomIdx;
        s1.primitives = {{71.6168f, 0.15433f}, {13.0450f, 0.53533f}, {3.2550f, 0.44463f}};
        basisSet.push_back(s1);

        // 2s Valence
        BasisFunction s2;
        s2.center = pos; s2.type = ShellType::S; s2.atomIndex = atomIdx;
        s2.primitives = {{3.42525f, -0.09996f}, {0.62391f, 0.39951f}, {0.16886f, 0.73603f}};
        basisSet.push_back(s2);

        // 2p Valence (Shared exponents for px, py, pz in STO-3G)
        std::vector<GaussianPrimitive> pPrims = {{3.42525f, 0.15591f}, {0.62391f, 0.60768f}, {0.16886f, 0.39195f}};
        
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
        
        // Pack 3 primitives into float4 components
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