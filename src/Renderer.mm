// Renderer.mm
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
static const int kMaxBasisFunctions = 256;  // Support for 6-31G on medium molecules
static const float kInternalScale = 0.5f;   // Performance-optimized Resolution Scaling
static const int kVoxelRes = 512;           // High-resolution 3D Grid

struct RendererImpl {
    id<MTLDevice> device;
    id<MTLCommandQueue> commandQueue;
    id<MTLRenderPipelineState> renderPSO;
    id<MTLRenderPipelineState> upscalePSO;
    id<MTLComputePipelineState> voxelizePSO; 
    
    id<MTLTexture> lowResTexture;
    id<MTLTexture> voxelTexture;            
    
    id<MTLBuffer> uniformBuffers[kMaxBuffersInFlight];
    id<MTLBuffer> matrixBuffers[kMaxBuffersInFlight];
    id<MTLBuffer> basisBufferPool[kMaxBuffersInFlight];
    
    uint32_t lastGeoVersion = 0xFFFFFFFF;
    int lastViewMode = -1;
    int lastSelectedIdx = -1;
    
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
    // Attempt to load shaders from standard locations
    std::string shaderPath = "Shaders.metal";
    std::ifstream t(shaderPath);
    if (!t.is_open()) t.open("../src/Shaders.metal");
    
    std::stringstream buffer;
    buffer << t.rdbuf();
    NSString *source =[NSString stringWithUTF8String:buffer.str().c_str()];
    id<MTLLibrary> library =[out->device newLibraryWithSource:source options:nil error:&error];
    
    if (!library) {
        std::cerr << "Metal Shader Error: " << [[error localizedDescription] UTF8String] << std::endl;
    }

    // 1. Volume Raymarching Pipeline
    MTLRenderPipelineDescriptor *pd = [MTLRenderPipelineDescriptor new];
    pd.vertexFunction =[library newFunctionWithName:@"vertex_main"];
    pd.fragmentFunction = [library newFunctionWithName:@"fragment_main"];
    pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm; 
    pd.colorAttachments[0].blendingEnabled = YES;
    pd.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
    pd.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    out->renderPSO = [out->device newRenderPipelineStateWithDescriptor:pd error:&error];

    // 2. Post-Process Upscale Pipeline
    MTLRenderPipelineDescriptor *upd =[MTLRenderPipelineDescriptor new];
    upd.vertexFunction = [library newFunctionWithName:@"vertex_main"];
    upd.fragmentFunction = [library newFunctionWithName:@"upscale_fragment"];
    upd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    out->upscalePSO =[out->device newRenderPipelineStateWithDescriptor:upd error:&error];

    // 3. Voxelization Compute Pipeline
    out->voxelizePSO = [out->device newComputePipelineStateWithFunction:[library newFunctionWithName:@"voxelize_comp"] error:&error];

    // 4. Voxel Texture Allocation (3D)
    MTLTextureDescriptor *vtd = [MTLTextureDescriptor new];
    vtd.textureType = MTLTextureType3D;
    vtd.pixelFormat = MTLPixelFormatR32Float;
    vtd.width = kVoxelRes;
    vtd.height = kVoxelRes;
    vtd.depth = kVoxelRes;
    vtd.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
    vtd.storageMode = MTLStorageModePrivate; 
    out->voxelTexture =[out->device newTextureWithDescriptor:vtd];

    // 5. Shared Buffer Initialization
    for(int i=0; i<kMaxBuffersInFlight; i++) {
        out->uniformBuffers[i] =[out->device newBufferWithLength:sizeof(GlobalUniforms) options:MTLResourceStorageModeShared];
        out->basisBufferPool[i] =[out->device newBufferWithLength:kMaxBasisFunctions * sizeof(GPUBasisFunction) options:MTLResourceStorageModeShared];
        out->matrixBuffers[i] =[out->device newBufferWithLength:kMaxBasisFunctions * kMaxBasisFunctions * sizeof(float) options:MTLResourceStorageModeShared];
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

    // --- 1. Update Uniforms and Grid Bounds ---
    GlobalUniforms updatedUniforms = uniforms;
    updatedUniforms.resolutionScale = kInternalScale;
    // Standardized large grid for split-valence sets
    updatedUniforms.gridMin = simd_make_float4(-24.0f, -24.0f, -24.0f, 1.0f);
    updatedUniforms.gridMax = simd_make_float4( 24.0f,  24.0f,  24.0f, 1.0f);
    memcpy(out->uniformBuffers[out->currentBufferIndex].contents, &updatedUniforms, sizeof(GlobalUniforms));
    
    auto gpuBasis = mol.getGPUBasisData();
    if (!gpuBasis.empty()) {
        size_t copySize = std::min(gpuBasis.size(), (size_t)kMaxBasisFunctions) * sizeof(GPUBasisFunction);
        memcpy(out->basisBufferPool[out->currentBufferIndex].contents, gpuBasis.data(), copySize);
    }

    // --- 2. UHF Density Aggregation ---
    size_t N = mol.basisSet.size();
    if (N > 0 && N <= kMaxBasisFunctions) {
        float* matrixPtr = (float*)out->matrixBuffers[out->currentBufferIndex].contents;
        
        if (uniforms.viewMode == 0) { // Molecular Orbital View (Alpha set)
            const Eigen::MatrixXf& source = mol.coefficientMatrixAlpha;
            for(size_t i = 0; i < N; ++i)
                for(size_t j = 0; j < N; ++j)
                    matrixPtr[i * N + j] = source(i, j);
        } else { // Density View (Total Spin-Density)
            for(size_t i = 0; i < N; ++i) {
                for(size_t j = 0; j < N; ++j) {
                    matrixPtr[i * N + j] = mol.densityMatrixAlpha(i, j) + mol.densityMatrixBeta(i, j);
                }
            }
        }
    }

    id<MTLCommandBuffer> commandBuffer = [out->commandQueue commandBuffer];

    // --- 3. Compute Voxel Grid (Conditional Update) ---
    int currentSelectedIdx = (uniforms.viewMode == 0) ? uniforms.selectedMO : uniforms.selectedAO;
    bool stateChanged = (mol.geometryVersion != out->lastGeoVersion) || 
                        (uniforms.viewMode != out->lastViewMode) || 
                        (currentSelectedIdx != out->lastSelectedIdx);

    if (stateChanged) {
        id<MTLComputeCommandEncoder> computeEncoder = [commandBuffer computeCommandEncoder];
        [computeEncoder setComputePipelineState:out->voxelizePSO];
        [computeEncoder setTexture:out->voxelTexture atIndex:0];
        [computeEncoder setBuffer:out->uniformBuffers[out->currentBufferIndex] offset:0 atIndex:0];
        [computeEncoder setBuffer:out->basisBufferPool[out->currentBufferIndex] offset:0 atIndex:1];
        [computeEncoder setBuffer:out->matrixBuffers[out->currentBufferIndex] offset:0 atIndex:2];

        MTLSize threadsPerGroup = MTLSizeMake(8, 8, 8);
        MTLSize threadgroups = MTLSizeMake((kVoxelRes + 7) / 8, (kVoxelRes + 7) / 8, (kVoxelRes + 7) / 8);
        [computeEncoder dispatchThreadgroups:threadgroups threadsPerThreadgroup:threadsPerGroup];
        [computeEncoder endEncoding];

        out->lastGeoVersion = mol.geometryVersion;
        out->lastViewMode = uniforms.viewMode;
        out->lastSelectedIdx = currentSelectedIdx;
    }

    // --- 4. Render Step (Low-Res Volume Pass) ---
    CGSize layerSize = out->metalLayer.drawableSize;
    uint32_t lowResW = (uint32_t)(layerSize.width * kInternalScale);
    uint32_t lowResH = (uint32_t)(layerSize.height * kInternalScale);
    
    if (!out->lowResTexture || out->lowResTexture.width != lowResW || out->lowResTexture.height != lowResH) {
        MTLTextureDescriptor *td =[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:std::max(1u, lowResW) height:std::max(1u, lowResH) mipmapped:NO];
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        out->lowResTexture = [out->device newTextureWithDescriptor:td];
    }

    MTLRenderPassDescriptor *lowResRPD = [MTLRenderPassDescriptor renderPassDescriptor];
    lowResRPD.colorAttachments[0].texture = out->lowResTexture;
    lowResRPD.colorAttachments[0].loadAction = MTLLoadActionClear;
    lowResRPD.colorAttachments[0].clearColor = MTLClearColorMake(0.01, 0.01, 0.04, 1.0); 
    lowResRPD.colorAttachments[0].storeAction = MTLStoreActionStore;

    id<MTLRenderCommandEncoder> volumeEncoder =[commandBuffer renderCommandEncoderWithDescriptor:lowResRPD];
    [volumeEncoder setRenderPipelineState:out->renderPSO];
    [volumeEncoder setFragmentBuffer:out->uniformBuffers[out->currentBufferIndex] offset:0 atIndex:0];
    [volumeEncoder setFragmentTexture:out->voxelTexture atIndex:0];
    [volumeEncoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [volumeEncoder endEncoding];

    // --- 5. Presentation Step (Upscale + ImGui) ---
    id<CAMetalDrawable> drawable = [out->metalLayer nextDrawable];
    if (drawable) {
        MTLRenderPassDescriptor *fullResRPD = [MTLRenderPassDescriptor renderPassDescriptor];
        fullResRPD.colorAttachments[0].texture = drawable.texture;
        fullResRPD.colorAttachments[0].loadAction = MTLLoadActionClear;
        fullResRPD.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        fullResRPD.colorAttachments[0].storeAction = MTLStoreActionStore;

        ImGui_ImplMetal_NewFrame(fullResRPD); 
        id<MTLRenderCommandEncoder> finalEncoder =[commandBuffer renderCommandEncoderWithDescriptor:fullResRPD];
        [finalEncoder setRenderPipelineState:out->upscalePSO];
        [finalEncoder setFragmentTexture:out->lowResTexture atIndex:0];
        [finalEncoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        ImGui_ImplMetal_RenderDrawData(ImGui::GetDrawData(), commandBuffer, finalEncoder);
        [finalEncoder endEncoding];
        [commandBuffer presentDrawable:drawable];
    }

    [commandBuffer addCompletedHandler:^(id<MTLCommandBuffer> cb) {
        dispatch_semaphore_signal(out->inFlightSemaphore);
    }];
    [commandBuffer commit];
}