#ifndef RENDERER_HPP
#define RENDERER_HPP

#include <vector>
#include <simd/simd.h>
#include "Physics.hpp"

struct GLFWwindow;

// GlobalUniforms: Must match Shaders.metal exactly
// Aligned to 16-byte boundaries for Metal compatibility
struct GlobalUniforms {
    simd_float4x4 mvp;      // Traditional model-view-projection
    simd_float4x4 invView;  // Required for Raymarching (World space ray setup)
    simd_float4x4 invProj;  // Required for Raymarching (Screen to View setup)
    simd_float4 cameraPos;  // World-space camera position (.xyz)
    
    float time;
    int basisCount;
    int selectedMO;
    int selectedAO;    
    
    int viewMode;      // 0: MO, 1: Density, 2: AO
    int clippingActive;
    float clippingZ;
    float resolutionScale; // Controls the internal render resolution relative to window
};

class MetalRenderer {
public:
    MetalRenderer(GLFWwindow* window);
    ~MetalRenderer();

    // Renders the electronic structure based on the Molecule's current state
    void render(const Molecule& mol, const GlobalUniforms& uniforms);

    void* getImpl() { return impl; }

private:
    void* impl; 
};

#endif