cmake_minimum_required(VERSION 3.18)
project(QuantumInteract LANGUAGES C CXX OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_OSX_ARCHITECTURES "arm64")

# 1. Find Dependencies
find_package(glfw3 REQUIRED)

# --- EIGEN SETUP ---
# Standard Homebrew location for Eigen on Apple Silicon
set(EIGEN_PATH "/opt/homebrew/include/eigen3")
if(NOT EXISTS ${EIGEN_PATH})
    # Fallback for older Intel Macs or different setups
    set(EIGEN_PATH "/usr/local/include/eigen3")
endif()
# -------------------

# 2. ImGui Source Files
set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/libs/imgui")
set(IMGUI_SOURCES
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_metal.mm
)

# 3. Project Files (ADDED Integrals.cpp and Solver.cpp here)
add_executable(QuantumInteract 
    src/main.cpp 
    src/Renderer.mm
    src/Physics.cpp
    src/Integrals.cpp
    src/Solver.cpp
    ${IMGUI_SOURCES}
)

# 4. Include Paths (ADDED Eigen path here)
target_include_directories(QuantumInteract PRIVATE 
    include 
    src
    ${EIGEN_PATH}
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
    "-framework Accelerate" # Added for high-performance math on M1/M2/M3
)

# Copy shaders to build directory for runtime loading
file(COPY src/Shaders.metal DESTINATION ${CMAKE_BINARY_DIR})