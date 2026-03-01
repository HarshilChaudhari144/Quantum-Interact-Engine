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
static const int kMaxBasisFunctions = 32; // Limit for SSBO/Constant buffer size

struct RendererImpl {
    id<MTLDevice> device;
    id<MTLCommandQueue> commandQueue;
    id<MTLRenderPipelineState> renderPSO;
    id<MTLComputePipelineState> computePSO;
    
    id<MTLBuffer> pointBuffer; 
    
    id<MTLBuffer> uniformBuffers[kMaxBuffersInFlight];
    id<MTLBuffer> basisBuffers[kMaxBuffersInFlight];
    id<MTLBuffer> matrixBuffers[kMaxBuffersInFlight];
    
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
    
    // Setup Metal Layer on the GLFW window
    NSWindow *nswin = glfwGetCocoaWindow(window);
    out->metalLayer = [CAMetalLayer layer];
    out->metalLayer.device = out->device;
    out->metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm; 
    nswin.contentView.layer = out->metalLayer;
    nswin.contentView.wantsLayer = YES;

    // Load Shaders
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

    out->computePSO = [out->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"compute_points"] error:&error];
    
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction = [library newFunctionWithName:@"vertex_main"];
    pd.fragmentFunction = [library newFunctionWithName:@"fragment_main"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm; 
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne; 
    out->renderPSO = [out->device newRenderPipelineStateWithDescriptor:pd error:&error];

    // Allocate resources for triple-buffering
    for(int i=0; i<kMaxBuffersInFlight; i++) {
        out->uniformBuffers[i] = [out->device newBufferWithLength:sizeof(GlobalUniforms) options:MTLResourceStorageModeShared];
        out->basisBuffers[i] = [out->device newBufferWithLength:kMaxBasisFunctions * sizeof(GPUBasisFunction) options:MTLResourceStorageModeShared];
        out->matrixBuffers[i] = [out->device newBufferWithLength:kMaxBasisFunctions * kMaxBasisFunctions * sizeof(float) options:MTLResourceStorageModeShared];
    }

    // Fixed-size point cloud buffer (500k particles)
    out->pointBuffer = [out->device newBufferWithLength:500000 * sizeof(simd_float4) options:MTLResourceStorageModePrivate];
    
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
    
    // Barrier to prevent CPU from overwriting GPU-active buffers
    dispatch_semaphore_wait(out->inFlightSemaphore, DISPATCH_TIME_FOREVER);
    out->currentBufferIndex = (out->currentBufferIndex + 1) % kMaxBuffersInFlight;

    // 1. Update Uniforms (includes new viewMode and selectedAO)
    memcpy(out->uniformBuffers[out->currentBufferIndex].contents, &uniforms, sizeof(GlobalUniforms));
    
    // 2. Update Basis Data
    auto gpuBasis = mol.getGPUBasisData();
    if (!gpuBasis.empty()) {
        size_t copySize = std::min(gpuBasis.size(), (size_t)kMaxBasisFunctions) * sizeof(GPUBasisFunction);
        memcpy(out->basisBuffers[out->currentBufferIndex].contents, gpuBasis.data(), copySize);
    }
    
    // 3. Update Matrix Data (Only if needed for MO or Density modes)
    size_t N = mol.basisSet.size();
    if (N > 0 && N <= kMaxBasisFunctions && uniforms.viewMode != 2) {
        float* matrixPtr = (float*)out->matrixBuffers[out->currentBufferIndex].contents;
        const Eigen::MatrixXf& source = (uniforms.viewMode == 0) ? mol.coefficientMatrix : mol.densityMatrix;
        
        // Linearize Eigen matrix for GPU indexing
        for(size_t i = 0; i < N; ++i) {
            for(size_t j = 0; j < N; ++j) {
                matrixPtr[i * N + j] = source(i, j);
            }
        }
    }

    id<MTLCommandBuffer> commandBuffer = [out->commandQueue commandBuffer];
    
    // --- Compute Pass: Generate Point Cloud ---
    id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];
    [computeEncoder setComputePipelineState:out->computePSO];
    [computeEncoder setBuffer:out->pointBuffer offset:0 atIndex:0];
    [computeEncoder setBuffer:out->basisBuffers[out->currentBufferIndex] offset:0 atIndex:1];
    [computeEncoder setBuffer:out->uniformBuffers[out->currentBufferIndex] offset:0 atIndex:2];
    [computeEncoder setBuffer:out->matrixBuffers[out->currentBufferIndex] offset:0 atIndex:3];
    [computeEncoder dispatchThreads:MTLSizeMake(500000, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [computeEncoder endEncoding];

    // --- Render Pass: Draw Points and UI ---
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
    [renderEncoder setVertexBuffer:out->pointBuffer offset:0 atIndex:0];
    [renderEncoder setVertexBuffer:out->uniformBuffers[out->currentBufferIndex] offset:0 atIndex:1];
    [renderEncoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:500000];

    ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), commandBuffer, renderEncoder);
    [renderEncoder endEncoding];

    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        dispatch_semaphore_signal(out->inFlightSemaphore);
    }];

    [commandBuffer presentDrawable:drawable];
    [commandBuffer commit];
}