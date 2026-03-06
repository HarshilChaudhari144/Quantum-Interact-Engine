#include <GLFW/glfw3.h>
#include <vector>
#include <iostream>
#include <simd/simd.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_metal.h"

#include "Renderer.hpp"
#include "Physics.hpp"
#include "Solver.hpp"

// --- Global State ---
Molecule mol;
int selectedAtomIdx = 0;
int selectedMOIdx = 0;
int selectedAOIdx = 0;     
int currentViewMode = 1;   // 0: MO, 1: Density, 2: AO

// --- UI State Variables ---
int currentTheory = 0;         // Default to SCF (Accurate) | 0: EHT, 1: SCF
int scfMethod = 1;             // Default to DFT | 0: HF, 1: DFT
int currentBasisIdx = 1;       // Default to 6-31G | 0: STO-3G, 1: 6-31G
Solver::Config solverConfig;   // Config block for DIIS and Screening settings
GlobalUniforms uniforms;

// Increased camera distance because 6-31G basis sets are spatially diffuse
float cameraDistance = 22.0f;
float cameraYaw = 0.0f;    
float cameraPitch = 0.0f;  
bool autoSolve = false;         // Auto-solve on geometry change

// --- Math Helpers ---
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

simd_float4x4 make_perspective(float fov, float aspect, float near, float far) {
    float ys = 1.0f / tanf(fov * 0.5f);
    float xs = ys / aspect;
    float zs = far / (far - near);
    return {
        simd_make_float4(xs, 0, 0, 0),
        simd_make_float4(0, ys, 0, 0),
        simd_make_float4(0, 0, zs, 1),
        simd_make_float4(0, 0, -near * zs, 0)
    };
}

simd_float4x4 make_view_matrix(float distance, float yaw, float pitch) {
    float cy = cosf(yaw);
    float sy = sinf(yaw);
    simd_float4x4 rotY = {
        simd_make_float4(cy, 0, -sy, 0),
        simd_make_float4(0, 1, 0, 0),
        simd_make_float4(sy, 0, cy, 0),
        simd_make_float4(0, 0, 0, 1)
    };

    float cp = cosf(pitch);
    float sp = sinf(pitch);
    simd_float4x4 rotX = {
        simd_make_float4(1, 0, 0, 0),
        simd_make_float4(0, cp, sp, 0),
        simd_make_float4(0, -sp, cp, 0),
        simd_make_float4(0, 0, 0, 1)
    };

    simd_float4x4 view = simd_mul(rotX, rotY);
    view.columns[3] = simd_make_float4(0, 0, distance, 1);
    return view;
}

void solve_current_theory() {
    if (mol.atoms.empty()) return;
    if (currentTheory == 0) {
        Solver::solveEHT(mol);
    } else {
        // Ensure Solver uses the UI settings (DFT/HF, DIIS, etc.)
        solverConfig.theory = (scfMethod == 0) ? TheoryType::HF : TheoryType::DFT;
        Solver::solveUHF(mol, solverConfig); 
    }
}

void handle_input(GLFWwindow* window, bool& geometryChanged) {
    if (mol.atoms.empty()) return;
    float speed = 0.04f; // Steps of 0.04 Angstroms
    
    auto check_key = [&](int key, float dx, float dy, float dz) {
        if (glfwGetKey(window, key) == GLFW_PRESS) {
            simd_float3 currentAngstroms = mol.atoms[selectedAtomIdx].position * BOHR_TO_ANGSTROM;
            mol.updateAtomPosition(selectedAtomIdx, currentAngstroms + simd_make_float3(dx, dy, dz));
            geometryChanged = true;
        }
    };

    check_key(GLFW_KEY_W, 0, speed, 0);
    check_key(GLFW_KEY_S, 0, -speed, 0);
    check_key(GLFW_KEY_A, -speed, 0, 0);
    check_key(GLFW_KEY_D, speed, 0, 0);
    check_key(GLFW_KEY_Q, 0, 0, speed);
    check_key(GLFW_KEY_E, 0, 0, -speed);
}

int main() {
    if (!glfwInit()) return -1;

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    // Updated Title: Refined Engine v3.5
    GLFWwindow* window = glfwCreateWindow(1280, 720, "QuantumInteract Engine v3.5 (DIIS/Spherical D)", nullptr, nullptr);
    if (!window) return -1;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    int w_w, w_h, f_w, f_h;
    glfwGetWindowSize(window, &w_w, &w_h);
    glfwGetFramebufferSize(window, &f_w, &f_h);
    io.DisplayFramebufferScale = ImVec2((float)f_w/w_w, (float)f_h/w_h);

    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOther(window, true);
    MetalRenderer renderer(window);

    // Initial Scene: Carbon Dioxide (Standard test for rotational invariance)
    mol.addAtom("C", simd_make_float3( 0.000f,  0.000f,  0.000f));
    mol.addAtom("H", simd_make_float3( 0.629f,  0.629f,  0.629f));
    mol.addAtom("H", simd_make_float3( 0.629f, -0.629f, -0.629f));
    mol.addAtom("H", simd_make_float3(-0.629f,  0.629f, -0.629f));
    mol.addAtom("H", simd_make_float3(-0.629f, -0.629f,  0.629f));

    solve_current_theory();

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        
        bool geometryChanged = false;
        if (!io.WantCaptureKeyboard) {
            handle_input(window, geometryChanged);
        }

        if (geometryChanged && autoSolve) {
            solve_current_theory();
        }

        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::SetNextWindowSize(ImVec2(420, 720), ImGuiCond_FirstUseEver);
        ImGui::Begin("Quantum Chemistry Control");

        if (ImGui::CollapsingHeader("Solver Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* theories[] = { "Extended Hückel (Fast)", "Self-Consistent Field (Accurate)" };
            if (ImGui::Combo("Global Solver", &currentTheory, theories, 2)) {
                mol.resetDIIS();
                solve_current_theory();
            }
            
            if (currentTheory == 1) {
                const char* scfMethods[] = { "Hartree-Fock (Exact)", "DFT (LDA XC)" };
                if (ImGui::Combo("Theory Level", &scfMethod, scfMethods, 2)) {
                    mol.resetDIIS();
                    solve_current_theory();
                }

                const char* basisSets[] = { "STO-3G (Minimal)", "6-31G (Split-Valence)" };
                if (ImGui::Combo("Basis Set", &currentBasisIdx, basisSets, 2)) {
                    mol.currentBasis = (currentBasisIdx == 0) ? BasisType::STO_3G : BasisType::SIX_31G;
                    mol.buildBasisSet(); 
                    solve_current_theory();
                }

                ImGui::Separator();
                ImGui::TextColored(ImVec4(1.0f, 0.8f, 0.2f, 1.0f), "Acceleration & Math:");
                
                if (ImGui::Checkbox("DIIS Convergence Acceleration", &solverConfig.useDIIS)) {
                    mol.resetDIIS();
                    solve_current_theory();
                }
                if (solverConfig.useDIIS) {
                    ImGui::SliderInt("DIIS Memory depth", &solverConfig.diisMaxHistory, 2, 12);
                }

                if (ImGui::Checkbox("Schwarz Screening", &solverConfig.useSchwarz)) solve_current_theory();
                if (ImGui::Checkbox("RI-J Density Fitting", &solverConfig.useRI)) solve_current_theory();

                ImGui::Separator();
                if (mol.isConverged) 
                    ImGui::TextColored(ImVec4(0, 1, 0, 1), "STATUS: Converged");
                else 
                    ImGui::TextColored(ImVec4(1, 0, 0, 1), "STATUS: Solving...");
                
                ImGui::Text("Iterations: %d", mol.lastIterationCount);
                ImGui::Text("Delta E: %.8f a.u.", mol.lastDeltaE);
                
                ImGui::Text("Total Energy:      %.6f Hartrees", mol.totalEnergy);
                ImGui::TextColored(ImVec4(0.7f, 0.7f, 0.7f, 1.0f), "  (%.2f eV)", mol.totalEnergy * 27.2114f);
            }
        }

        if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* modes[] = { "Molecular Orbital (MO)", "Total Density", "Atomic Orbital (AO)" };
            ImGui::Combo("View Mode", &currentViewMode, modes, 3);
            
            int maxIdx = (int)mol.basisSet.size() - 1;
            if (currentViewMode == 0) {
                ImGui::SliderInt("MO Index", &selectedMOIdx, 0, std::max(0, maxIdx));

                ImGui::TextColored(ImVec4(1, 1, 0, 1), "Alpha Orbital Energies (eV):");
                ImGui::BeginChild("EnergyList", ImVec2(0, 150), true);
                for (int i = 0; i < (int)mol.orbitalEnergiesAlpha.size(); ++i) {
                    float energy = mol.orbitalEnergiesAlpha[i];
                    bool isSelected = (i == selectedMOIdx);
                    ImVec4 color = (i < mol.numAlpha) ? ImVec4(0.4f, 1.0f, 0.4f, 1.0f) : ImVec4(0.7f, 0.7f, 1.0f, 1.0f);
                    
                    if (isSelected) ImGui::Selectable("##hidden", true);
                    ImGui::SameLine();
                    ImGui::TextColored(color, "MO %d: %.3f eV %s", i, energy, (i < mol.numAlpha ? "[OCC]" : "[VIR]"));
                }
                ImGui::EndChild();
            } else if (currentViewMode == 2) {
                ImGui::SliderInt("AO Index", &selectedAOIdx, 0, std::max(0, maxIdx));
                if (maxIdx >= 0 && selectedAOIdx < (int)mol.basisSet.size()) {
                    const char* typeStr = "Unknown";
                    ShellType st = mol.basisSet[selectedAOIdx].type;
                    
                    if (st == ShellType::S) typeStr = "S (Spherical)";
                    else if (st <= ShellType::Pz) typeStr = "P (Lobed)";
                    else if (st >= ShellType::Dxx && st <= ShellType::Dyz) typeStr = "D (Cartesian 6-set)";
                    else {
                        // Advanced Spherical Labels
                        switch(st) {
                            case ShellType::Dz2:   typeStr = "D-z2 (Spherical donut)"; break;
                            case ShellType::Dxz_s: typeStr = "D-xz (Spherical)"; break;
                            case ShellType::Dyz_s: typeStr = "D-yz (Spherical)"; break;
                            case ShellType::Dx2y2: typeStr = "D-x2y2 (Spherical clover)"; break;
                            case ShellType::Dxy_s: typeStr = "D-xy (Spherical)"; break;
                            default: typeStr = "D (Spherical Harmonics)"; break;
                        }
                    }
                    ImGui::Text("Orbital Type: %s", typeStr);
                }
            }
            ImGui::Checkbox("Clipping Plane", (bool*)&uniforms.clippingActive);
            if (uniforms.clippingActive) ImGui::SliderFloat("Z Position", &uniforms.clippingZ, -10.0f, 10.0f);
        }

        if (ImGui::CollapsingHeader("Camera & Scene")) {
            ImGui::SliderFloat("Distance", &cameraDistance, 5.0f, 100.0f);
            ImGui::SliderFloat("Yaw", &cameraYaw, -M_PI, M_PI);
            ImGui::SliderFloat("Pitch", &cameraPitch, -M_PI * 0.45f, M_PI * 0.45f);
            
            ImGui::Separator();
            if (ImGui::Button("Cycle Selection")) selectedAtomIdx = (selectedAtomIdx + 1) % std::max((int)mol.atoms.size(), 1);
            ImGui::SameLine();
            ImGui::Checkbox("Auto-Solve", &autoSolve);

            ImGui::Separator();
            if (ImGui::Button("Add H")) mol.addAtom("H", {2,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add C")) mol.addAtom("C", {2,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add O")) mol.addAtom("O", {2,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add Kr")) mol.addAtom("Kr", {2,0,0}); 
            if (ImGui::Button("Reset Scene")) {
                mol.atoms.clear(); mol.basisSet.clear(); mol.resetDIIS(); selectedAtomIdx = 0;
            }
        }

        ImGui::End();

        // --- Render Sync ---
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        float aspect = (float)width / (float)height;
        
        simd_float4x4 proj = make_perspective(45.0f * (M_PI / 180.0f), aspect, 0.1f, 150.0f);
        simd_float4x4 view = make_view_matrix(cameraDistance, cameraYaw, cameraPitch);

        uniforms.mvp = simd_mul(proj, view);
        uniforms.invView = simd_inverse(view);
        uniforms.invProj = simd_inverse(proj);
        uniforms.cameraPos = simd_make_float4(uniforms.invView.columns[3].x, uniforms.invView.columns[3].y, uniforms.invView.columns[3].z, 1.0f);
        uniforms.basisCount = (int)mol.basisSet.size();
        uniforms.selectedMO = selectedMOIdx;
        uniforms.selectedAO = selectedAOIdx;
        uniforms.viewMode = currentViewMode;

        ImGui::Render();
        renderer.render(mol, uniforms);
    }

    ImGui_ImplGlfw_Shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}