#ifndef RENDERER_HPP
#define RENDERER_HPP

#include <vector>
#include <simd/simd.h>
#include "Physics.hpp"

struct GLFWwindow;

// Updated to match Shaders.metal and the Phase 4 logic
struct GlobalUniforms {
    simd_float4x4 mvp;
    float time;
    int basisCount;    // Replaces atomCount
    int selectedMO;    // New: Which orbital column to show
    int viewMode;      // New: 0 for MO, 1 for Density
    int clippingActive;
    float clippingZ;
};

class MetalRenderer {
public:
    MetalRenderer(GLFWwindow* window);
    ~MetalRenderer();

    // Changed signature: Now takes the Molecule object (which holds the matrices)
    // instead of a vector of AtomData.
    void render(const Molecule& mol, const GlobalUniforms& uniforms);

    void* getImpl() { return impl; }

private:
    void* impl; 
};

#endif