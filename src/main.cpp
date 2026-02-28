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
int currentViewMode = 1;   // 0: MO, 1: Total Density
int currentTheory = 0;     // 0: EHT (Fast), 1: RHF (Accurate)
GlobalUniforms uniforms;

float cameraDistance = 15.0f;
simd_float2 cameraRotation = { 0.0f, 0.0f };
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

void solve_current_theory() {
    if (currentTheory == 0) {
        Solver::solveEHT(mol);
    } else {
        Solver::solveRHF(mol);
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
    GLFWwindow* window = glfwCreateWindow(1280, 720, "QuantumInteract Engine v1.0", nullptr, nullptr);
    if (!window) return -1;

    // --- High-DPI Setup for Mac ---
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

    // --- Initial Scene: Water Molecule (H2O) ---
    // mol.addAtom("O", simd_make_float3(0, 0, 0));
    // mol.addAtom("H", simd_make_float3(1.8f, 1.4f, 0));
    // mol.addAtom("H", simd_make_float3(-1.8f, 1.4f, 0));
    mol.addAtom("H", simd_make_float3(0, 0, 0));
    mol.addAtom("C", simd_make_float3(2.5f, 0, 0));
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

        // --- Main UI Panel ---
        ImGui::SetNextWindowSize(ImVec2(400, 600), ImGuiCond_FirstUseEver);
        ImGui::Begin("Quantum Chemistry Control");

        if (ImGui::CollapsingHeader("Solver Settings", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* theories[] = { "Extended Hückel (Fast)", "Hartree-Fock (Accurate)" };
            if (ImGui::Combo("Theory Mode", &currentTheory, theories, 2)) {
                solve_current_theory();
            }
            
            if (currentTheory == 1) {
                if (mol.isRHFConverged) {
                    ImGui::TextColored(ImVec4(0, 1, 0, 1), "STATUS: RHF Converged");
                } else {
                    ImGui::TextColored(ImVec4(1, 0, 0, 1), "STATUS: Unconverged (Check Console)");
                }
                ImGui::Text("Iterations: %d", mol.lastIterationCount);
                ImGui::Text("Last Delta E: %.8f", mol.lastDeltaE);
            }
        }

        if (ImGui::CollapsingHeader("Energy Readout", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Text("Nuclear Repulsion:  %.4f Ha", mol.nuclearEnergy);
            ImGui::Text("Electronic Energy: %.4f Ha", mol.electronicEnergy);
            ImGui::Separator();
            ImGui::TextColored(ImVec4(1, 1, 0, 1), "Total Energy:      %.4f Ha", mol.totalEnergy);
        }

        if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* modes[] = { "Molecular Orbital", "Total Density" };
            ImGui::Combo("View Mode", &currentViewMode, modes, 2);
            
            if (currentViewMode == 0) {
                ImGui::SliderInt("MO Index", &selectedMOIdx, 0, (int)mol.basisSet.size() - 1);
            }
            
            ImGui::Checkbox("Enable Clipping", (bool*)&uniforms.clippingActive);
            if (uniforms.clippingActive) {
                ImGui::SliderFloat("Clip Z", &uniforms.clippingZ, -5.0f, 5.0f);
            }
        }

        if (ImGui::CollapsingHeader("Scene Management")) {
            if (ImGui::Button("Add H")) mol.addAtom("H", {5,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add C")) mol.addAtom("C", {5,0,0});
            ImGui::SameLine();
            if (ImGui::Button("Add O")) mol.addAtom("O", {5,0,0});

            if (ImGui::Button("Clear Molecule")) {
                mol.atoms.clear();
                mol.basisSet.clear();
            }

            ImGui::Separator();
            ImGui::Text("Selected Atom: %d [%s]", selectedAtomIdx, mol.atoms.empty() ? "None" : mol.atoms[selectedAtomIdx].element.c_str());
            if (ImGui::Button("Next Atom")) {
                selectedAtomIdx = (selectedAtomIdx + 1) % std::max((int)mol.atoms.size(), 1);
            }
            ImGui::SliderFloat("Camera Distance", &cameraDistance, 5.0f, 50.0f);
        }

        ImGui::End();

        // --- Render Preparation ---
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        float aspect = (float)width / (float)height;
        
        simd_float4x4 proj = make_perspective(45.0f * (M_PI / 180.0f), aspect, 0.1f, 100.0f);
        simd_float4x4 view = {
            simd_make_float4(1, 0, 0, 0),
            simd_make_float4(0, 1, 0, 0),
            simd_make_float4(0, 0, 1, 0),
            simd_make_float4(0, 0, cameraDistance, 1) 
        };

        uniforms.mvp = simd_mul(proj, view);
        uniforms.time = (float)glfwGetTime();
        uniforms.basisCount = (int)mol.basisSet.size();
        uniforms.selectedMO = selectedMOIdx;
        uniforms.viewMode = currentViewMode;

        ImGui::Render();
        renderer.render(mol, uniforms);
    }

    ImGui_ImplGlfw_Shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}