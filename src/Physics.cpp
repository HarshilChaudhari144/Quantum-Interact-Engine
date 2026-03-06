#include "Physics.hpp"
#include "Integrals.hpp"
#include <iostream>
#include <cmath>
#include <algorithm>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

// Helper to calculate the normalization constant for a specific primitive Gaussian.
static float calculatePrimitiveNorm(float alpha, ShellType type) {
    float sNorm = std::pow(2.0f * alpha / (float)M_PI, 0.75f);
    switch (type) {
        case ShellType::S: return sNorm;
        case ShellType::Px: case ShellType::Py: case ShellType::Pz:
            return sNorm * std::sqrt(4.0f * alpha);
        // Cartesian D-orbitals
        case ShellType::Dxx: case ShellType::Dyy: case ShellType::Dzz:
            return sNorm * (4.0f * alpha) / std::sqrt(3.0f);
        case ShellType::Dxy: case ShellType::Dxz: case ShellType::Dyz:
            return sNorm * (4.0f * alpha);
        // Spherical D-orbitals (Normalized to the same factor as Cartesian cross-terms)
        case ShellType::Dz2: case ShellType::Dx2y2: 
        case ShellType::Dxy_s: case ShellType::Dxz_s: case ShellType::Dyz_s:
            return sNorm * (4.0f * alpha);
        default: return sNorm;
    }
}

void Molecule::addAtom(std::string element, simd_float3 pos) {
    int z = 0;
    if (element == "H")  z = 1;
    else if (element == "C") z = 6;
    else if (element == "O") z = 8;
    else if (element == "Kr") z = 36;
    
    simd_float3 posBohr = pos * ANGSTROM_TO_BOHR;
    atoms.push_back({element, posBohr, z});
    
    geometryVersion++;
    isConverged = false; 
    resetDIIS(); // Critical: History is invalid for new geometry
    
    buildBasisSet();
    assignElectrons(0, 1); 
    calculateNuclearRepulsion();
}

void Molecule::updateAtomPosition(int index, simd_float3 newPos) {
    if (index >= 0 && index < (int)atoms.size()) {
        simd_float3 posBohr = newPos * ANGSTROM_TO_BOHR;
        atoms[index].position = posBohr;
        
        geometryVersion++;
        isConverged = false;
        resetDIIS(); // Critical: History is invalid for moved atoms
        
        buildBasisSet(); 
        calculateNuclearRepulsion();
    }
}

void Molecule::assignElectrons(int charge, int multiplicity) {
    int totalElectrons = getTotalElectrons() - charge;
    if ((totalElectrons % 2) == (multiplicity % 2)) {
        multiplicity = (totalElectrons % 2 == 0) ? 1 : 2; 
    }
    numAlpha = (totalElectrons + multiplicity - 1) / 2;
    numBeta = totalElectrons - numAlpha;
}

void Molecule::buildBasisSet() {
    basisSet.clear();
    for (int i = 0; i < (int)atoms.size(); ++i) {
        if (currentBasis == BasisType::SIX_31G) {
            add631G(atoms[i].atomicNumber, atoms[i].position, i);
        } else {
            addSTO3G(atoms[i].atomicNumber, atoms[i].position, i);
        }
    }

    long N = (long)basisSet.size();
    if (N > 0) {
        densityMatrixAlpha = Eigen::MatrixXf::Zero(N, N);
        coefficientMatrixAlpha = Eigen::MatrixXf::Identity(N, N);
        densityMatrixBeta = Eigen::MatrixXf::Zero(N, N);
        coefficientMatrixBeta = Eigen::MatrixXf::Identity(N, N);
        overlapMatrix = Eigen::MatrixXf::Identity(N, N);
    }
    
    buildAuxiliaryBasis();
    buildIntegrationGrid();
}

void Molecule::buildAuxiliaryBasis() {
    auxiliaryBasisSet.clear();
    auto add_aux = [&](int atomIdx, simd_float3 pos, ShellType type, float alpha) {
        float norm_d = calculatePrimitiveNorm(alpha, type);
        auxiliaryBasisSet.push_back({pos, type, {{alpha, norm_d}}, atomIdx, false});
    };

    float alphas[] = { 10.0f, 2.5f, 0.6f, 0.15f };
    for (int i = 0; i < (int)atoms.size(); ++i) {
        simd_float3 p = atoms[i].position;
        for (float alpha : alphas) {
            add_aux(i, p, ShellType::S, alpha);
            add_aux(i, p, ShellType::Px, alpha);
            add_aux(i, p, ShellType::Py, alpha);
            add_aux(i, p, ShellType::Pz, alpha);
        }
    }
}

void Molecule::buildIntegrationGrid() {
    integrationGrid.clear();
    
    // --- Advanced Lebedev-Becke Quadrature ---
    const int numRadial = 30; 
    const float R_max = 6.0f; 
    
    // Standard 50-point Lebedev Grid (Order 11)
    std::vector<Integrals::LebedevPoint> lebedev = Integrals::getLebedevGrid(11);
    float dr = R_max / (float)numRadial;

    for (int i = 0; i < (int)atoms.size(); ++i) {
        for (int r_step = 1; r_step <= numRadial; ++r_step) {
            float r = (float)r_step * dr;
            // Radial volume element: 4*PI * r^2 * dr
            float radialWeight = 4.0f * (float)M_PI * r * r * dr;

            for (const auto& lp : lebedev) {
                simd_float3 pos = atoms[i].position + lp.pos * r;
                
                // Calculate Becke fuzzy-voronoi weight
                float beckeW = Integrals::calculateBeckeWeight(*this, i, pos);
                
                if (beckeW > 1e-6f) {
                    float totalWeight = radialWeight * lp.w * beckeW;
                    integrationGrid.push_back({pos, totalWeight});
                }
            }
        }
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
    auto add_shell = [&](ShellType type, std::vector<GaussianPrimitive> prims, bool isSph = false) {
        for (auto& p : prims) p.d *= calculatePrimitiveNorm(p.alpha, type);
        basisSet.push_back({pos, type, prims, atomIdx, isSph});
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
        add_shell(ShellType::Px, pPrims); add_shell(ShellType::Py, pPrims); add_shell(ShellType::Pz, pPrims);
    }
    else if (atomicNumber == 36) { // Krypton with Spherical D-orbitals
        float a1s = 2600.0f, a2sp = 550.0f, a3sp = 120.0f, a3d = 52.0f, a4sp = 3.8f;
        add_shell(ShellType::S, {{a1s, 0.15f}, {a1s*0.25f, 0.53f}, {a1s*0.08f, 0.44f}});
        add_shell(ShellType::S, {{a2sp, -0.10f}, {a2sp*0.25f, 0.40f}, {a2sp*0.08f, 0.73f}});
        std::vector<GaussianPrimitive> p2Prims = {{a2sp, 0.15f}, {a2sp*0.25f, 0.60f}, {a2sp*0.08f, 0.39f}};
        add_shell(ShellType::Px, p2Prims); add_shell(ShellType::Py, p2Prims); add_shell(ShellType::Pz, p2Prims);
        add_shell(ShellType::S, {{a3sp, -0.15f}, {a3sp*0.25f, 0.45f}, {a3sp*0.08f, 0.80f}});
        std::vector<GaussianPrimitive> p3Prims = {{a3sp, 0.20f}, {a3sp*0.25f, 0.65f}, {a3sp*0.08f, 0.45f}};
        add_shell(ShellType::Px, p3Prims); add_shell(ShellType::Py, p3Prims); add_shell(ShellType::Pz, p3Prims);
        
        // 5 Spherical D-Orbitals replace 6 Cartesian
        std::vector<GaussianPrimitive> d3Prims = {{a3d, 0.31f}, {a3d*0.25f, 0.58f}, {a3d*0.08f, 0.21f}};
        add_shell(ShellType::Dz2, d3Prims, true); add_shell(ShellType::Dxz_s, d3Prims, true); 
        add_shell(ShellType::Dyz_s, d3Prims, true); add_shell(ShellType::Dx2y2, d3Prims, true); 
        add_shell(ShellType::Dxy_s, d3Prims, true);
        
        add_shell(ShellType::S, {{a4sp, -0.20f}, {a4sp*0.25f, 0.50f}, {a4sp*0.08f, 0.85f}});
        std::vector<GaussianPrimitive> p4Prims = {{a4sp, 0.25f}, {a4sp*0.25f, 0.70f}, {a4sp*0.08f, 0.55f}};
        add_shell(ShellType::Px, p4Prims); add_shell(ShellType::Py, p4Prims); add_shell(ShellType::Pz, p4Prims);
    }
}

void Molecule::add631G(int atomicNumber, simd_float3 pos, int atomIdx) {
    auto add_shell = [&](ShellType type, std::vector<GaussianPrimitive> prims, bool isSph = false) {
        for (auto& p : prims) p.d *= calculatePrimitiveNorm(p.alpha, type);
        basisSet.push_back({pos, type, prims, atomIdx, isSph});
    };

    if (atomicNumber == 1) { 
        add_shell(ShellType::S, {{18.7311f, 0.03349f}, {2.82539f, 0.23473f}, {0.64012f, 0.81376f}});
        add_shell(ShellType::S, {{0.16128f, 1.0f}});
    } 
    else if (atomicNumber == 6) { 
        add_shell(ShellType::S, {{3047.52f, 0.00183f}, {457.369f, 0.01404f}, {103.948f, 0.06884f}, 
                                 {29.2101f, 0.23218f}, {9.28666f, 0.46794f}, {3.16392f, 0.36231f}}); 
        std::vector<GaussianPrimitive> sp_s = {{7.86827f, -0.11933f}, {1.88128f, -0.16085f}, {0.54425f, 1.14345f}};
        std::vector<GaussianPrimitive> sp_p = {{7.86827f, 0.06900f}, {1.88128f, 0.31642f}, {0.54425f, 0.74431f}};
        add_shell(ShellType::S, sp_s);
        add_shell(ShellType::Px, sp_p); add_shell(ShellType::Py, sp_p); add_shell(ShellType::Pz, sp_p);
        add_shell(ShellType::S, {{0.16871f, 1.0f}}); 
        add_shell(ShellType::Px, {{0.16871f, 1.0f}}); add_shell(ShellType::Py, {{0.16871f, 1.0f}}); add_shell(ShellType::Pz, {{0.16871f, 1.0f}});
    } 
    else if (atomicNumber == 8) { 
        add_shell(ShellType::S, {{5484.67f, 0.00183f}, {825.235f, 0.01395f}, {188.047f, 0.06844f}, 
                                 {52.9645f, 0.23271f}, {16.8975f, 0.47019f}, {5.79742f, 0.35852f}});
        std::vector<GaussianPrimitive> sp_s = {{15.5396f, -0.11448f}, {3.59993f, -0.16540f}, {1.01376f, 1.14810f}};
        std::vector<GaussianPrimitive> sp_p = {{15.5396f, 0.06606f}, {3.59993f, 0.31060f}, {1.01376f, 0.74970f}};
        add_shell(ShellType::S, sp_s);
        add_shell(ShellType::Px, sp_p); add_shell(ShellType::Py, sp_p); add_shell(ShellType::Pz, sp_p);
        add_shell(ShellType::S, {{0.27001f, 1.0f}});
        add_shell(ShellType::Px, {{0.27001f, 1.0f}}); add_shell(ShellType::Py, {{0.27001f, 1.0f}}); add_shell(ShellType::Pz, {{0.27001f, 1.0f}});
    } else {
        addSTO3G(atomicNumber, pos, atomIdx); 
    }
}

std::vector<GPUBasisFunction> Molecule::getGPUBasisData() const {
    std::vector<GPUBasisFunction> data;
    for (const auto& bf : basisSet) {
        GPUBasisFunction gbf;
        gbf.center = simd_make_float4(bf.center.x, bf.center.y, bf.center.z, (float)bf.type);
        gbf.alphas = simd_make_float4(bf.primitives.size() > 0 ? bf.primitives[0].alpha : 0, 
                                      bf.primitives.size() > 1 ? bf.primitives[1].alpha : 0, 
                                      bf.primitives.size() > 2 ? bf.primitives[2].alpha : 0, 0.0f);
        gbf.coeffs = simd_make_float4(bf.primitives.size() > 0 ? bf.primitives[0].d : 0, 
                                      bf.primitives.size() > 1 ? bf.primitives[1].d : 0, 
                                      bf.primitives.size() > 2 ? bf.primitives[2].d : 0, 0.0f);
        data.push_back(gbf);
    }
    return data;
}

int Molecule::getTotalElectrons() const {
    int total = 0;
    for (const auto& a : atoms) total += a.atomicNumber;
    return total;
}