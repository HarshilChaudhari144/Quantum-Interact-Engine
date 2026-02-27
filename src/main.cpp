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
int currentViewMode = 0; // 0: MO, 1: Density
GlobalUniforms uniforms;

float cameraDistance = 25.0f;
simd_float2 cameraRotation = { 0.0f, 0.0f };

// --- Math Helpers ---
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

void handle_input(GLFWwindow* window, bool& geometryChanged) {
    if (mol.atoms.empty()) return;
    float speed = 0.08f;
    Atom& sel = mol.atoms[selectedAtomIdx];

    auto check_key = [&](int key, float dx, float dy, float dz) {
        if (glfwGetKey(window, key) == GLFW_PRESS) {
            sel.position.x += dx;
            sel.position.y += dy;
            sel.position.z += dz;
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
    GLFWwindow* window = glfwCreateWindow(1200, 900, "QuantumInteract Engine", nullptr, nullptr);
    if (!window) return -1;

    // --- High-DPI Setup ---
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

    // --- Initial Scene: Hydrogen Fluoride or Carbon-Hydrogen ---
    mol.addAtom("C", simd_make_float3(0, 0, 0));
    mol.addAtom("H", simd_make_float3(2.5f, 0, 0));
    
    // Initial Physics Solve
    Solver::solveEHT(mol);

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        
        bool geometryChanged = false;
        handle_input(window, geometryChanged);

        if (geometryChanged) {
            mol.buildBasisSet();  // Update basis positions
            Solver::solveEHT(mol); // Re-run Quantum Solver
        }

        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // --- UI Panel ---
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
        ImGui::SetNextWindowSize(ImVec2(350, 450), ImGuiCond_FirstUseEver);
        ImGui::Begin("Quantum Workbench");

        if (ImGui::CollapsingHeader("Molecular Stats", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Text("Basis Functions: %d", (int)mol.basisSet.size());
            ImGui::Text("Electrons: %d", mol.getTotalElectrons());
            ImGui::Separator();
            
            if (ImGui::Button("Add Hydrogen")) mol.addAtom("H", {5,0,0});
            if (ImGui::Button("Reset Scene")) {
                mol.atoms.clear();
                mol.addAtom("C", {0,0,0});
                mol.addAtom("H", {2.5,0,0});
                Solver::solveEHT(mol);
            }
        }

        if (ImGui::CollapsingHeader("Visualization", ImGuiTreeNodeFlags_DefaultOpen)) {
            const char* modes[] = { "Molecular Orbital", "Total Density" };
            ImGui::Combo("View Mode", &currentViewMode, modes, 2);
            
            if (currentViewMode == 0) {
                ImGui::SliderInt("MO Index", &selectedMOIdx, 0, mol.basisSet.size() - 1);
                ImGui::TextColored(ImVec4(0, 0.8, 1, 1), "Cyan: Positive Phase");
                ImGui::TextColored(ImVec4(1, 0, 0.8, 1), "Magenta: Negative Phase");
            }
        }

        if (ImGui::CollapsingHeader("Interaction", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Text("Selected Atom: %s (#%d)", mol.atoms[selectedAtomIdx].element.c_str(), selectedAtomIdx);
            if (ImGui::Button("Switch Selection")) {
                selectedAtomIdx = (selectedAtomIdx + 1) % mol.atoms.size();
            }
            ImGui::SliderFloat("Camera Distance", &cameraDistance, 5.0f, 50.0f);
        }

        ImGui::End();

        // --- Matrix Updates ---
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