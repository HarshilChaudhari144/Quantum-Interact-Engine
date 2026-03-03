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
int currentTheory = 0;     // 0: EHT (Fast), 1: RHF (Accurate)
GlobalUniforms uniforms;

float cameraDistance = 5.0f;
float cameraYaw = 0.0f;    
float cameraPitch = 0.0f;  
bool autoSolve = true;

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
        // Updated to call the UHF solver
        Solver::solveUHF(mol);
    }
}

void handle_input(GLFWwindow* window, bool& geometryChanged) {
    if (mol.atoms.empty()) return;
    float speed = 0.05f;
    
    auto check_key = [&](int key, float dx, float dy, float dz) {
        if (glfwGetKey(window, key) == GLFW_PRESS) {
            simd_float3 pos = mol.atoms[selectedAtomIdx].position;
            mol.updateAtomPosition(selectedAtomIdx, pos + simd_make_float3(dx, dy, dz));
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
    GLFWwindow* window = glfwCreateWindow(1280, 720, "QuantumInteract Engine v1.2", nullptr, nullptr);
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

    // mol.addAtom("C", simd_make_float3(0, 0, 0));

    // mol.addAtom("C", simd_make_float3( 0.000f,  0.000f,  0.000f));
    // mol.addAtom("H", simd_make_float3( 0.629f,  0.629f,  0.629f));
    // mol.addAtom("H", simd_make_float3( 0.629f, -0.629f, -0.629f));
    // mol.addAtom("H", simd_make_float3(-0.629f,  0.629f, -0.629f));
    // mol.addAtom("H", simd_make_float3(-0.629f, -0.629f,  0.629f));

    // mol.addAtom("O", simd_make_float3( 0.0000f,  0.0000f,  0.0000f));
    // mol.addAtom("H", simd_make_float3( 0.0000f,  0.9584f,  0.0000f));
    // mol.addAtom("H", simd_make_float3( 0.9264f, -0.2403f,  0.0000f));

    // mol.addAtom("O", simd_make_float3(0.000f, 0.000f, 0.000f));
    // mol.addAtom("O", simd_make_float3(1.207f, 0.000f, 0.000f));

    // // Carbon Ring
    // mol.addAtom("C", simd_make_float3( 1.397f,  0.000f,  0.000f));
    // mol.addAtom("C", simd_make_float3( 0.699f,  1.210f,  0.000f));
    // mol.addAtom("C", simd_make_float3(-0.699f,  1.210f,  0.000f));
    // mol.addAtom("C", simd_make_float3(-1.397f,  0.000f,  0.000f));
    // mol.addAtom("C", simd_make_float3(-0.699f, -1.210f,  0.000f));
    // mol.addAtom("C", simd_make_float3( 0.699f, -1.210f,  0.000f));

    // // Hydrogen Atoms (outer ring)
    // mol.addAtom("H", simd_make_float3( 2.481f,  0.000f,  0.000f));
    // mol.addAtom("H", simd_make_float3( 1.241f,  2.149f,  0.000f));
    // mol.addAtom("H", simd_make_float3(-1.241f,  2.149f,  0.000f));
    // mol.addAtom("H", simd_make_float3(-2.481f,  0.000f,  0.000f));
    // mol.addAtom("H", simd_make_float3(-1.241f, -2.149f,  0.000f));
    // mol.addAtom("H", simd_make_float3( 1.241f, -2.149f,  0.000f));

    // // Add Oxygen and Hydrogen (Distance ~0.96 Angstroms)
    // mol.addAtom("O", simd_make_float3(0.0000f, 0.0000f, 0.0000f));
    // mol.addAtom("H", simd_make_float3(0.0000f, 0.9600f, 0.0000f));
    // // Configure as a Radical
    // // Charge = 0 (Neutral OH)
    // // Multiplicity = 2 (Doublet / Radical)
    // mol.assignElectrons(0, 2); 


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

        ImGui::SetNextWindowSize(ImVec2(400, 650), ImGuiCond_FirstUseEver);
        ImGui::Begin("Quantum Chemistry Control");

        if (ImGui::CollapsingHeader("Solver Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* theories[] = { "Extended Hückel (Fast)", "Unrestricted HF (Accurate)" };
            if (ImGui::Combo("Theory Mode", &currentTheory, theories, 2)) {
                solve_current_theory();
            }
            
            if (currentTheory == 1) {
                // Updated to use the new 'isConverged' flag from Physics.hpp
                if (mol.isConverged) 
                    ImGui::TextColored(ImVec4(0, 1, 0, 1), "STATUS: UHF Converged");
                else 
                    ImGui::TextColored(ImVec4(1, 0, 0, 1), "STATUS: Unconverged");
                ImGui::Text("Last Delta E: %.8f", mol.lastDeltaE);
            }
        }

        if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* modes[] = { "Molecular Orbital (MO)", "Total Density", "Atomic Orbital (AO)" };
            ImGui::Combo("View Mode", &currentViewMode, modes, 3);
            
            int maxIdx = (int)mol.basisSet.size() - 1;
            if (currentViewMode == 0) {
                ImGui::SliderInt("MO Index", &selectedMOIdx, 0, std::max(0, maxIdx));

                // --- NEW: Orbital Energy List ---
                ImGui::TextColored(ImVec4(1, 1, 0, 1), "Orbital Energy Levels (Alpha):");
                ImGui::BeginChild("EnergyList", ImVec2(0, 150), true);
                for (int i = 0; i < (int)mol.orbitalEnergiesAlpha.size(); ++i) {
                    float energy = mol.orbitalEnergiesAlpha[i];
                    
                    // Highlight the currently selected MO
                    bool isSelected = (i == selectedMOIdx);
                    
                    // Color code: Occupied (Greenish) vs Virtual (Grey/Blue)
                    ImVec4 color = (i < mol.numAlpha) ? ImVec4(0.4f, 1.0f, 0.4f, 1.0f) : ImVec4(0.7f, 0.7f, 1.0f, 1.0f);
                    
                    if (isSelected) ImGui::Selectable("##hidden", true); // Visual highlight bar
                    ImGui::SameLine();
                    
                    ImGui::TextColored(color, "MO %d: %.3f eV %s", 
                        i, energy, (i < mol.numAlpha ? "[OCC]" : "[VIR]"));
                }
                ImGui::EndChild();

                // Display HOMO-LUMO Gap if applicable
                if (mol.numAlpha > 0 && mol.numAlpha < (int)mol.orbitalEnergiesAlpha.size()) {
                    float gap = mol.orbitalEnergiesAlpha[mol.numAlpha] - mol.orbitalEnergiesAlpha[mol.numAlpha - 1];
                    ImGui::Text("HOMO-LUMO Gap: %.3f eV", gap);
                }
            } else if (currentViewMode == 2) {
                ImGui::SliderInt("AO Index", &selectedAOIdx, 0, std::max(0, maxIdx));
                if (maxIdx >= 0 && selectedAOIdx < (int)mol.basisSet.size()) {
                    const char* typeStr = "Unknown";
                    ShellType st = mol.basisSet[selectedAOIdx].type;
                    if (st == ShellType::S) typeStr = "S (Spherical)";
                    else if (st <= ShellType::Pz) typeStr = "P (Lobed)";
                    else typeStr = "D (Cloverleaf/Donut)";
                    
                    ImGui::Text("Orbital Type: %s", typeStr);
                }
            }
            
            ImGui::Checkbox("Enable Clipping", (bool*)&uniforms.clippingActive);
            if (uniforms.clippingActive) {
                ImGui::SliderFloat("Clip Z", &uniforms.clippingZ, -10.0f, 10.0f);
            }
        }

        if (ImGui::CollapsingHeader("Camera & Interaction", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::SliderFloat("Zoom", &cameraDistance, -5.0f, 50.0f);
            ImGui::SliderFloat("Yaw", &cameraYaw, -M_PI, M_PI);
            ImGui::SliderFloat("Pitch", &cameraPitch, -M_PI * 0.5f, M_PI * 0.5f);
            
            ImGui::Separator();
            ImGui::Text("Selected Atom: %d [%s]", selectedAtomIdx, mol.atoms.empty() ? "None" : mol.atoms[selectedAtomIdx].element.c_str());
            if (ImGui::Button("Cycle Atom Selection")) {
                selectedAtomIdx = (selectedAtomIdx + 1) % std::max((int)mol.atoms.size(), 1);
            }
        }

        if (ImGui::CollapsingHeader("Scene Management")) {
            if (ImGui::Button("Add H")) mol.addAtom("H", {2,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add C")) mol.addAtom("C", {2,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add O")) mol.addAtom("O", {2,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add Kr")) mol.addAtom("Kr", {2,0,0}); 

            if (ImGui::Button("Clear Molecule")) {
                mol.atoms.clear();
                mol.basisSet.clear();
                selectedAtomIdx = 0;
            }
        }

        ImGui::End();

        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        float aspect = (float)width / (float)height;
        
        simd_float4x4 proj = make_perspective(45.0f * (M_PI / 180.0f), aspect, 0.1f, 100.0f);
        simd_float4x4 view = make_view_matrix(cameraDistance, cameraYaw, cameraPitch);

        // --- UPDATED RAYMARCHING UNIFORMS ---
        uniforms.mvp = simd_mul(proj, view);
        uniforms.invView = simd_inverse(view);
        uniforms.invProj = simd_inverse(proj);
        
        // Extract camera position from inverse view matrix (Column 3)
        uniforms.cameraPos = simd_make_float4(uniforms.invView.columns[3].x, 
                                             uniforms.invView.columns[3].y, 
                                             uniforms.invView.columns[3].z, 
                                             1.0f);

        uniforms.time = (float)glfwGetTime();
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