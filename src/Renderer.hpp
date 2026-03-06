// Renderer.hpp
#ifndef RENDERER_HPP
#define RENDERER_HPP

#include <vector>
#include <simd/simd.h>
#include "Physics.hpp"

struct GLFWwindow;

// GlobalUniforms: Must match Shaders.metal exactly
// Aligned to 16-byte boundaries for Metal compatibility
struct GlobalUniforms {
    simd_float4x4 mvp;      // 64 bytes
    simd_float4x4 invView;  // 64 bytes
    simd_float4x4 invProj;  // 64 bytes
    simd_float4 cameraPos;  // 16 bytes (World-space camera position)
    
    float time;             // 4 bytes
    int basisCount;         // 4 bytes
    int selectedMO;         // 4 bytes
    int selectedAO;         // 4 bytes
    
    int viewMode;           // 4 bytes (0: MO, 1: Density, 2: AO)
    int clippingActive;     // 4 bytes
    float clippingZ;        // 4 bytes
    float resolutionScale;  // 4 bytes (Half-res scaling factor)

    simd_float4 gridMin;    // 16 bytes (World space start of voxel grid)
    simd_float4 gridMax;    // 16 bytes (World space end of voxel grid)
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