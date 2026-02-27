cmake_minimum_required(VERSION 3.18)
project(QuantumInteract LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_OSX_ARCHITECTURES "arm64")

# 1. Find Dependencies
find_package(glfw3 REQUIRED)

# 2. ImGui Source Files (Add these to your libs/imgui folder)
set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libs/imgui")
set(IMGUI_SOURCES
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_metal.mm
)

# 3. Project Files
add_executable(QuantumInteract 
    src/main.cpp 
    src/Renderer.mm
    src/Physics.cpp
    ${IMGUI_SOURCES}
)

# 4. Include Paths
target_include_directories(QuantumInteract PRIVATE 
    include 
    ${IMGUI_DIR} 
    ${IMGUI_DIR}/backends
)

# 5. Frameworks and Libraries
target_link_libraries(QuantumInteract PRIVATE
    glfw
    "-framework Metal"
    "-framework MetalKit"
    "-framework Foundation"
    "-framework QuartzCore"
    "-framework AppKit"
)

# Copy shaders to build directory for runtime loading
file(COPY src/Shaders.metal DESTINATION ${CMAKE_BINARY_DIR})