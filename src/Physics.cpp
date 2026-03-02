#include "Physics.hpp"
#include <iostream>
#include <cmath>

void Molecule::addAtom(std::string element, simd_float3 pos) {
    int z = 0;
    if (element == "H")  z = 1;
    else if (element == "C") z = 6;
    else if (element == "O") z = 8;
    else if (element == "Kr") z = 36;
    
    atoms.push_back({element, pos, z});
    
    geometryVersion++;
    isRHFConverged = false; 
    
    buildBasisSet();
    calculateNuclearRepulsion();
}

void Molecule::updateAtomPosition(int index, simd_float3 newPos) {
    if (index >= 0 && index < (int)atoms.size()) {
        atoms[index].position = newPos;
        geometryVersion++;
        isRHFConverged = false;
        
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
    for (int i = 0; i < (int)atoms.size(); ++i) {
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
    auto add_shell = [&](ShellType type, const std::vector<GaussianPrimitive>& prims) {
        BasisFunction bf;
        bf.center = pos;
        bf.atomIndex = atomIdx;
        bf.type = type;
        bf.primitives = prims;
        basisSet.push_back(bf);
    };

    // --- 1. HYDROGEN (1s) ---
    if (atomicNumber == 1) {
        add_shell(ShellType::S, {{3.42525f, 0.15433f}, {0.62391f, 0.53533f}, {0.16886f, 0.44463f}});
    } 
    // --- 2. CARBON (6) / OXYGEN (8) ---
    else if (atomicNumber == 6 || atomicNumber == 8) {
        float s1_alpha = (atomicNumber == 6) ? 71.6168f : 130.7093f;
        float s2_alpha = (atomicNumber == 6) ? 3.42525f : 5.03315f;
        
        // 1s
        add_shell(ShellType::S, {{s1_alpha, 0.15433f}, {s1_alpha*0.18f, 0.53533f}, {s1_alpha*0.045f, 0.44463f}});
        // 2s
        add_shell(ShellType::S, {{s2_alpha, -0.09996f}, {s2_alpha*0.18f, 0.39951f}, {s2_alpha*0.045f, 0.73603f}});
        // 2p (x, y, z)
        std::vector<GaussianPrimitive> pPrims = {{s2_alpha, 0.15591f}, {s2_alpha*0.18f, 0.60768f}, {s2_alpha*0.045f, 0.39195f}};
        for (int t = 1; t <= 3; ++t) add_shell(static_cast<ShellType>(t), pPrims);
    }
    // --- 3. KRYPTON (36) ---
    else if (atomicNumber == 36) {
        // Exponents for Kr shells (Approximated STO-3G)
        float a1s = 2600.0f, a2sp = 550.0f, a3sp = 120.0f, a3d = 52.0f, a4sp = 3.8f;

        // n=1: 1s
        add_shell(ShellType::S, {{a1s, 0.15f}, {a1s*0.25f, 0.53f}, {a1s*0.08f, 0.44f}});
        
        // n=2: 2s, 2p
        add_shell(ShellType::S, {{a2sp, -0.10f}, {a2sp*0.25f, 0.40f}, {a2sp*0.08f, 0.73f}});
        std::vector<GaussianPrimitive> p2Prims = {{a2sp, 0.15f}, {a2sp*0.25f, 0.60f}, {a2sp*0.08f, 0.39f}};
        for(int i=1; i<=3; i++) add_shell(static_cast<ShellType>(i), p2Prims);
        
        // n=3: 3s, 3p, 3d
        add_shell(ShellType::S, {{a3sp, -0.15f}, {a3sp*0.25f, 0.45f}, {a3sp*0.08f, 0.80f}});
        std::vector<GaussianPrimitive> p3Prims = {{a3sp, 0.20f}, {a3sp*0.25f, 0.65f}, {a3sp*0.08f, 0.45f}};
        for(int i=1; i<=3; i++) add_shell(static_cast<ShellType>(i), p3Prims);
        
        // 3d (The crucial cloverleaf orbitals)
        std::vector<GaussianPrimitive> d3Prims = {{a3d, 0.31f}, {a3d*0.25f, 0.58f}, {a3d*0.08f, 0.21f}};
        for(int i=4; i<=8; i++) add_shell(static_cast<ShellType>(i), d3Prims);
        
        // n=4: 4s, 4p (Valence)
        add_shell(ShellType::S, {{a4sp, -0.20f}, {a4sp*0.25f, 0.50f}, {a4sp*0.08f, 0.85f}});
        std::vector<GaussianPrimitive> p4Prims = {{a4sp, 0.25f}, {a4sp*0.25f, 0.70f}, {a4sp*0.08f, 0.55f}};
        for(int i=1; i<=3; i++) add_shell(static_cast<ShellType>(i), p4Prims);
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