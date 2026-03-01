#ifndef RENDERER_HPP
#define RENDERER_HPP

#include <vector>
#include <simd/simd.h>
#include "Physics.hpp"

struct GLFWwindow;

// GlobalUniforms: Must match Shaders.metal exactly
// Aligned to 16-byte boundaries for Metal compatibility
struct GlobalUniforms {
    simd_float4x4 mvp;
    float time;
    int basisCount;
    int selectedMO;      // MO index (Column in C matrix)
    int selectedAO;      // NEW: AO index (Specific basis function)
    int viewMode;        // 0: MO, 1: Density, 2: Atomic Orbital (AO)
    int clippingActive;
    float clippingZ;
    float padding[2];    // Explicit padding for alignment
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