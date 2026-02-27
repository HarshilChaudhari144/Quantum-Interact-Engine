#include <GLFW/glfw3.h>
#include <vector>
#include <iostream>
#include <simd/simd.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_metal.h"

#include "Renderer.hpp"
#include "Physics.hpp"

// --- Global State ---
std::vector<Atom> scene;
int selectedAtomIdx = 0;
GlobalUniforms uniforms;
float cameraDistance = 20.0f; // Increased default zoom
float cameraRotationX = 0.0f;
float cameraRotationY = 0.0f;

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

void handle_input(GLFWwindow* window) {
    if (scene.empty()) return;
    float speed = 0.1f;
    Atom& sel = scene[selectedAtomIdx];

    if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS) sel.position.y += speed;
    if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS) sel.position.y -= speed;
    if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS) sel.position.x -= speed;
    if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS) sel.position.x += speed;
    if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS) sel.position.z += speed;
    if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS) sel.position.z -= speed;
}

int main() {
    if (!glfwInit()) return -1;

    glfwWindowHint(GLFW_CLIENT_API, GLFW_NO_API);
    GLFWwindow* window = glfwCreateWindow(1200, 900, "QuantumInteract Engine", nullptr, nullptr);
    if (!window) return -1;

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    
    // --- HIGH-DPI Setup ---
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    
    int window_w, window_h, display_w, display_h;
    glfwGetWindowSize(window, &window_w, &window_h);
    glfwGetFramebufferSize(window, &display_w, &display_h);
    if (window_w > 0) {
        io.DisplayFramebufferScale = ImVec2((float)display_w / window_w, (float)display_h / window_h);
    }

    // --- Glassmorphism Style ---
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 8.0f;
    style.Colors[ImGuiCol_WindowBg] = ImVec4(0.05f, 0.05f, 0.12f, 0.75f); // 75% Alpha
    style.Colors[ImGuiCol_TitleBgActive] = ImVec4(0.1f, 0.1f, 0.3f, 0.8f);

    ImGui_ImplGlfw_InitForOther(window, true);
    MetalRenderer renderer(window);

    scene.emplace_back("C", simd_make_float3(0, 0, 0));
    scene.emplace_back("H", simd_make_float3(2.5f, 0, 0));

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        handle_input(window);

        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        // --- SINGLE SIDEBAR WINDOW ---
        ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_Always);
        ImGui::SetNextWindowSize(ImVec2(320, display_h / io.DisplayFramebufferScale.y - 20), ImGuiCond_Always);
        
        ImGuiWindowFlags window_flags = ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoCollapse;
        ImGui::Begin("Quantum Workbench", nullptr, window_flags);
        
        if (ImGui::CollapsingHeader("Atom Inspector", ImGuiTreeNodeFlags_DefaultOpen)) {
            ImGui::Text("Active Atom: %s", scene[selectedAtomIdx].element.c_str());
            if (ImGui::Button("Next Atom (Tab)")) {
                selectedAtomIdx = (selectedAtomIdx + 1) % scene.size();
            }
            
            Atom& sel = scene[selectedAtomIdx];
            ImGui::Separator();
            
            const char* orbitalNames[] = { "1s", "2s", "2px", "2py", "2pz" };
            ImGui::Combo("Lobe Type", &sel.selectedOrbitalIndex, orbitalNames, 5);
            ImGui::Checkbox("Show Combined Density", &sel.showCombinedDensity);
            ImGui::DragFloat3("Position", (float*)&sel.position, 0.1f, -8.0f, 8.0f);
        }

        if (ImGui::CollapsingHeader("Bonding Engine", ImGuiTreeNodeFlags_DefaultOpen)) {
            static bool active = false;
            ImGui::Checkbox("Simulate Interaction", &active);
            uniforms.bond.active = active ? 1 : 0;
            
            ImGui::SliderFloat("Transition Alpha", &uniforms.bond.transition, 0.0f, 1.0f);
            
            if (active) {
                float overlap = QuantumMath::calculateOverlap(scene[0], scene[1]);
                QuantumMath::solveBond(overlap, uniforms.bond.c1, uniforms.bond.c2);
                ImGui::Text("Calculated Overlap: %.3f", overlap);
            }
        }

        if (ImGui::CollapsingHeader("Surgical View", ImGuiTreeNodeFlags_DefaultOpen)) {
            static bool clipActive = false;
            static float clipZ = 0.0f;
            
            ImGui::Checkbox("Enable Cross-Section", &clipActive);
            ImGui::SliderFloat("Slice Depth", &clipZ, -5.0f, 5.0f);
            
            uniforms.clippingActive = clipActive ? 1 : 0;
            uniforms.clippingZ = clipZ;
        }

        if (ImGui::CollapsingHeader("Viewport Settings")) {
            ImGui::SliderFloat("Camera Distance", &cameraDistance, 5.0f, 40.0f);
            ImGui::Text("Use WASD/QE to move atoms");
        }

        ImGui::End(); // Matches the ONLY ImGui::Begin()

        // --- UPDATE MATRICES ---
        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        float aspect = (float)width / (float)height;
        
        simd_float4x4 proj = make_perspective(45.0f * (M_PI / 180.0f), aspect, 0.1f, 100.0f);
        
        // CAMERA OFFSET: Shift X by -2.0 to move atoms to the right, clear of the sidebar
        simd_float4x4 view = {
            simd_make_float4(1, 0, 0, 0),
            simd_make_float4(0, 1, 0, 0),
            simd_make_float4(0, 0, 1, 0),
            simd_make_float4(-2.0f, 0.0f, cameraDistance, 1) 
        };

        uniforms.mvp = simd_mul(proj, view);
        uniforms.time = (float)glfwGetTime();
        uniforms.atomCount = (int)scene.size();
        uniforms.bond.atomA_idx = 0;
        uniforms.bond.atomB_idx = 1;

        std::vector<AtomData> gpuAtoms;
        for(const auto& a : scene) gpuAtoms.push_back(a.getGPUData());

        ImGui::Render();

        renderer.render(gpuAtoms, uniforms);
    }

    ImGui_ImplGlfw_Shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();

    return 0;
}