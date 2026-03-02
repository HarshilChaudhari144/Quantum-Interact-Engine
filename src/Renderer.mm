#import "Renderer.hpp"
#import "Physics.hpp"
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#import <MetalKit/MetalKit.h>

#define GLFW_EXPOSE_NATIVE_COCOA
#import <GLFW/glfw3.h>
#import <GLFW/glfw3native.h>

#include "imgui.h"
#include "imgui_impl_metal.h"
#include <fstream>
#include <sstream>
#include <iostream>

static const int kMaxBuffersInFlight = 3;
static const int kMaxBasisFunctions = 64; 

struct RendererImpl {
    id<MTLDevice> device;
    id<MTLCommandQueue> commandQueue;
    id<MTLRenderPipelineState> renderPSO;
    
    id<MTLBuffer> uniformBuffers[kMaxBuffersInFlight];
    id<MTLBuffer> matrixBuffers[kMaxBuffersInFlight];
    id<MTLBuffer> basisBufferPool[kMaxBuffersInFlight];
    
    dispatch_semaphore_t inFlightSemaphore;
    uint8_t currentBufferIndex = 0;
    CAMetalLayer *metalLayer;
};

MetalRenderer::MetalRenderer(GLFWwindow* window) {
    RendererImpl* out = new RendererImpl();
    impl = out;

    out->device = MTLCreateSystemDefaultDevice();
    out->commandQueue = [out->device newCommandQueue];
    out->inFlightSemaphore = dispatch_semaphore_create(kMaxBuffersInFlight);
    
    NSWindow *nswin = glfwGetCocoaWindow(window);
    out->metalLayer = [CAMetalLayer layer];
    out->metalLayer.device = out->device;
    out->metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm; 
    nswin.contentView.layer = out->metalLayer;
    nswin.contentView.wantsLayer = YES;

    NSError *error = nil;
    std::string shaderPath = "Shaders.metal";
    std::ifstream t(shaderPath);
    if (!t.is_open()) t.open("../src/Shaders.metal");
    
    std::stringstream buffer;
    buffer << t.rdbuf();
    NSString *source = [NSString stringWithUTF8String:buffer.str().c_str()];
    id<MTLLibrary> library = [out->device newLibraryWithSource:source options:nil error:&error];
    
    if (!library) {
        std::cerr << "Metal Shader Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [library newFunctionWithName:@"vertex_main"];
    pd.fragmentFunction = [library newFunctionWithName:@"fragment_main"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm; 
    
    // --- ENABLE STANDARD ALPHA BLENDING FOR VOLUMETRIC RAYMARCHING ---
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    pd.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    
    out->renderPSO = [out->device newRenderPipelineStateWithDescriptor:pd error:&error];

    for(int i=0; i<kMaxBuffersInFlight; i++) {
        out->uniformBuffers[i] = [out->device newBufferWithLength:sizeof(GlobalUniforms) options:MTLResourceStorageModeShared];
        out->basisBufferPool[i] = [out->device newBufferWithLength:kMaxBasisFunctions * sizeof(GPUBasisFunction) options:MTLResourceStorageModeShared];
        out->matrixBuffers[i] = [out->device newBufferWithLength:kMaxBasisFunctions * kMaxBasisFunctions * sizeof(float) options:MTLResourceStorageModeShared];
    }
    
    ImGui_ImplMetal_Init(out->device);
}

MetalRenderer::~MetalRenderer() {
    RendererImpl* out = (RendererImpl*)impl;
    for(int i=0; i<kMaxBuffersInFlight; i++) dispatch_semaphore_signal(out->inFlightSemaphore);
    ImGui_ImplMetal_Shutdown();
    delete out;
}

void MetalRenderer::render(const Molecule& mol, const GlobalUniforms& uniforms) {
    RendererImpl* out = (RendererImpl*)impl;
    
    dispatch_semaphore_wait(out->inFlightSemaphore, DISPATCH_TIME_FOREVER);
    out->currentBufferIndex = (out->currentBufferIndex + 1) % kMaxBuffersInFlight;

    // 1. Update Uniforms
    memcpy(out->uniformBuffers[out->currentBufferIndex].contents, &uniforms, sizeof(GlobalUniforms));
    
    // 2. Update Basis Data
    auto gpuBasis = mol.getGPUBasisData();
    if (!gpuBasis.empty()) {
        size_t copySize = std::min(gpuBasis.size(), (size_t)kMaxBasisFunctions) * sizeof(GPUBasisFunction);
        memcpy(out->basisBufferPool[out->currentBufferIndex].contents, gpuBasis.data(), copySize);
    }
    
    // 3. Update Matrix Data
    size_t N = mol.basisSet.size();
    if (N > 0 && N <= kMaxBasisFunctions && uniforms.viewMode != 2) {
        float* matrixPtr = (float*)out->matrixBuffers[out->currentBufferIndex].contents;
        const Eigen::MatrixXf& source = (uniforms.viewMode == 0) ? mol.coefficientMatrix : mol.densityMatrix;
        
        for(size_t i = 0; i < N; ++i) {
            for(size_t j = 0; j < N; ++j) {
                matrixPtr[i * N + j] = source(i, j);
            }
        }
    }

    id<MTLCommandBuffer> commandBuffer = [out->commandQueue commandBuffer];
    
    // Compute encoder is removed as point generation is no longer required.

    id<CAMetalDrawable> drawable = [out->metalLayer nextDrawable];
    if (!drawable) {
        dispatch_semaphore_signal(out->inFlightSemaphore);
        return;
    }

    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = drawable.texture;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.03, 1.0); 
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    ImGui_ImplMetal_NewFrame(rpd); 

    id<MTLRenderCommandEncoder> renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:rpd];
    [renderEncoder setRenderPipelineState:out->renderPSO];
    
    // Vertex Stage: Pass uniforms for quad generation
    [renderEncoder setVertexBuffer:out->uniformBuffers[out->currentBufferIndex] offset:0 atIndex:1];
    
    // Fragment Stage: Pass all quantum data required for Procedural Raymarching
    [renderEncoder setFragmentBuffer:out->uniformBuffers[out->currentBufferIndex] offset:0 atIndex:0];
    [renderEncoder setFragmentBuffer:out->basisBufferPool[out->currentBufferIndex] offset:0 atIndex:1];
    [renderEncoder setFragmentBuffer:out->matrixBuffers[out->currentBufferIndex] offset:0 atIndex:2];
    
    // Draw 3 vertices of a full-screen triangle
    [renderEncoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];

    ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), commandBuffer, renderEncoder);
    [renderEncoder endEncoding];

    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        dispatch_semaphore_signal(out->inFlightSemaphore);
    }];

    [commandBuffer presentDrawable:drawable];
    [commandBuffer commit];
}