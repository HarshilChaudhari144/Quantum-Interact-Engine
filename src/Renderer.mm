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

struct RendererImpl {
    id<MTLDevice> device;
    id<MTLCommandQueue> commandQueue;
    id<MTLRenderPipelineState> renderPSO;
    id<MTLComputePipelineState> computePSO;
    id<MTLBuffer> vertexBuffer; 
    CAMetalLayer *metalLayer;
};

MetalRenderer::MetalRenderer(GLFWwindow* window) {
    RendererImpl* out = new RendererImpl();
    impl = out;

    out->device = MTLCreateSystemDefaultDevice();
    out->commandQueue = [out->device newCommandQueue];
    
    // 1. Setup Layer
    NSWindow *nswin = glfwGetCocoaWindow(window);
    out->metalLayer = [CAMetalLayer layer];
    out->metalLayer.device = out->device;
    out->metalLayer.pixelFormat = MTLPixelFormatBGRA8Unorm; 
    nswin.contentView.layer = out->metalLayer;
    nswin.contentView.wantsLayer = YES;

    // 2. Load Shader Source
    NSError *error = nil;
    std::string shaderPath = "Shaders.metal";
    std::ifstream t(shaderPath);
    if (!t.is_open()) { t.open("../Shaders.metal"); }
    if (!t.is_open()) {
        printf("ERROR: Shaders.metal not found!\n");
        exit(1);
    }
    
    std::stringstream buffer;
    buffer << t.rdbuf();
    NSString *source = [NSString stringWithUTF8String:buffer.str().c_str()];
    id<MTLLibrary> library = [out->device newLibraryWithSource:source options:nil error:&error];
    if (!library) {
        printf("SHADER ERROR: %s\n", [[error localizedDescription] UTF8String]);
        exit(1);
    }

    // 3. Setup Compute Pipeline
    id<MTLFunction> kernelFn = [library newFunctionWithName:@"compute_points"];
    out->computePSO = [out->device newComputePipelineStateWithFunction:kernelFn error:&error];

    // 4. Setup Render Pipeline (THE FIX IS HERE)
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.label = @"CloudRenderPipeline";
    pd.vertexFunction = [library newFunctionWithName:@"vertex_main"];
    pd.fragmentFunction = [library newFunctionWithName:@"fragment_main"];
    
    // Explicitly associate the color attachment
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm; 
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOne;
    
    // FORCE these to 1 and invalid to prevent the "0" error
    pd.rasterSampleCount = 1; 
    pd.depthAttachmentPixelFormat = MTLPixelFormatInvalid;
    pd.stencilAttachmentPixelFormat = MTLPixelFormatInvalid;
    
    out->renderPSO = [out->device newRenderPipelineStateWithDescriptor:pd error:&error];
    if (!out->renderPSO) {
        printf("PIPELINE ERROR: %s\n", [[error localizedDescription] UTF8String]);
        exit(1);
    }

    // Allocate Buffer
    out->vertexBuffer = [out->device newBufferWithLength:500000 * sizeof(simd_float4) 
                                                 options:MTLResourceStorageModePrivate];
    
    // Initialize ImGui Metal
    ImGui_ImplMetal_Init(out->device);
}

MetalRenderer::~MetalRenderer() {
    ImGui_ImplMetal_Shutdown();
    delete (RendererImpl*)impl;
}

void MetalRenderer::render(const std::vector<AtomData>& atoms, const GlobalUniforms& uniforms) {
    RendererImpl* out = (RendererImpl*)impl;
    
    id<MTLCommandBuffer> commandBuffer = [out->commandQueue commandBuffer];
    id<CAMetalDrawable> drawable = [out->metalLayer nextDrawable];
    if (!drawable) return;

    // --- PHASE 1: COMPUTE ---
    id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];
    [computeEncoder setComputePipelineState:out->computePSO];
    [computeEncoder setBuffer:out->vertexBuffer offset:0 atIndex:0];
    
    id<MTLBuffer> atomBuf = [out->device newBufferWithBytes:atoms.data() 
                                                     length:atoms.size() * sizeof(AtomData) 
                                                    options:MTLResourceStorageModeShared];
    [computeEncoder setBuffer:atomBuf offset:0 atIndex:1];
    [computeEncoder setBytes:&uniforms length:sizeof(GlobalUniforms) atIndex:2];

    MTLSize gridSize = MTLSizeMake(500000, 1, 1);
    NSUInteger tgSize = out->computePSO.maxTotalThreadsPerThreadgroup;
    [computeEncoder dispatchThreads:gridSize threadsPerThreadgroup:MTLSizeMake(tgSize, 1, 1)];
    [computeEncoder endEncoding];

    // --- PHASE 2: RENDER ---
    MTLRenderPassDescriptor *rpd = [MTLRenderPassDescriptor renderPassDescriptor];
    rpd.colorAttachments[0].texture = drawable.texture;
    rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
    rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.01, 0.01, 0.03, 1.0);
    rpd.colorAttachments[0].storeAction = MTLStoreActionStore;

    // IMPORTANT: Call NewFrame here before encoding if you aren't doing it in main
    ImGui_ImplMetal_NewFrame(rpd); 

    id<MTLRenderCommandEncoder> renderEncoder = [commandBuffer renderCommandEncoderWithDescriptor:rpd];
    MTLViewport viewport = { 0.0, 0.0, (double)drawable.texture.width, (double)drawable.texture.height, 0.0, 1.0 };
    [renderEncoder setViewport:viewport];
    [renderEncoder setRenderPipelineState:out->renderPSO];
    [renderEncoder setVertexBuffer:out->vertexBuffer offset:0 atIndex:0];
    [renderEncoder setVertexBytes:&uniforms length:sizeof(GlobalUniforms) atIndex:1];
    
    [renderEncoder drawPrimitives:MTLPrimitiveTypePoint vertexStart:0 vertexCount:500000];

    // Draw UI
    ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), commandBuffer, renderEncoder);

    [renderEncoder endEncoding];
    [commandBuffer presentDrawable:drawable];
    [commandBuffer commit];
}