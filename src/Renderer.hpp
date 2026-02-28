#ifndef RENDERER_HPP
#define RENDERER_HPP

#include <vector>
#include <simd/simd.h>
#include "Physics.hpp"

struct GLFWwindow;

// Must match Shaders.metal exactly
struct GlobalUniforms {
    simd_float4x4 mvp;
    float time;
    int basisCount;
    int selectedMO;    
    int viewMode;      // 0: MO, 1: Density
    int clippingActive;
    float clippingZ;
};

class MetalRenderer {
public:
    MetalRenderer(GLFWwindow* window);
    ~MetalRenderer();

    // Now accepts the Molecule object to extract P and C matrices
    void render(const Molecule& mol, const GlobalUniforms& uniforms);

    void* getImpl() { return impl; }

private:
    void* impl; 
};

#endif