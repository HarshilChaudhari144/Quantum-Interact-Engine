#ifndef RENDERER_HPP
#define RENDERER_HPP

#include <vector>
#include <simd/simd.h>
#include "Physics.hpp"

struct GLFWwindow;

struct GlobalUniforms {
    simd_float4x4 mvp;
    float time;
    int atomCount;
    BondUniforms bond;
    // --- New Clipping Fields ---
    int clippingActive; // 0 for off, 1 for on
    float clippingZ;    // The depth of the cut
};

class MetalRenderer {
public:
    MetalRenderer(GLFWwindow* window);
    ~MetalRenderer();

    void beginFrame(); // <--- Add this line
    void render(const std::vector<AtomData>& atoms, const GlobalUniforms& uniforms);

    void* getImpl() { return impl; }

private:
    void* impl; 
};

#endif