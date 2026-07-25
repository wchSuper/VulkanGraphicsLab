<img width="2553" height="1348" alt="2" src="https://github.com/user-attachments/assets/fac2540c-f1b8-484f-b9ed-85663a463c85" /><img width="2538" height="1347" alt="1" src="https://github.com/user-attachments/assets/193b0e7f-4794-479a-aca7-77b0a5368385" />
<img width="2542" height="1344" alt="3" src="https://github.com/user-attachments/assets/47ad2dac-f8e7-43c6-9a78-038c019d9edb" />



# VulkanGraphicsLab

A Vulkan-based real-time rendering and simulation project supporting model viewing, PBR rendering, hardware ray tracing, and GPU-driven scene experiments.

## Features

- **PBR Rendering**: Physically Based Rendering with metallic-roughness workflow
- **Ray Tracing**: Hardware-accelerated ray tracing (requires RTX/RDNA2+ GPU)
- **Model Formats**: GLTF 2.0, GLB, OBJ
- **Material Support**: 
  - Base color / albedo maps
  - Metallic-roughness maps
  - Normal maps
  - Ambient occlusion maps
  - Emissive maps
- **Lighting**: Multiple light types (directional, point, spot)
- **ImGui Interface**: Real-time parameter adjustment

## Requirements

- Windows 10/11
- Vulkan 1.3 compatible GPU
- Vulkan SDK installed
- CMake 3.20+
- C++20 compatible compiler (MSVC 2022, GCC 11+, Clang 13+)

## Dependencies (included in 3rdparty/)

- GLFW - Window management
- GLM - Mathematics (from Vulkan SDK)
- tinyobjloader - OBJ model loading
- tinygltf - GLTF/GLB model loading
- stb_image - Image loading
- VulkanMemoryAllocator - Memory management
- Dear ImGui - User interface

## Building

```bash
# Configure
cmake -B build -S .

# Build
cmake --build build --config Release

# Run
./build/bin/Release/VulkanGraphicsLab.exe [model_path]
```

## Controls

| Input | Action |
|-------|--------|
| Left Mouse + Drag | Rotate camera |
| Mouse Wheel | Zoom in/out |
| H | Toggle UI |
| R | Switch render mode (PBR/Ray Tracing) |
| ESC | Exit |

## Project Structure

```
VulkanGraphicsLab/
├── CMakeLists.txt          # Build configuration
├── README.md
├── 3rdparty/               # Third-party libraries
├── assets/                 # Model and texture assets
├── shaders/                # GLSL shaders
│   ├── pbr.vert           # PBR vertex shader
│   ├── pbr.frag           # PBR fragment shader
│   ├── raytrace.rgen      # Ray generation shader
│   ├── raytrace.rmiss     # Ray miss shader
│   └── raytrace.rchit     # Ray closest hit shader
├── include/                # Header files
│   ├── Core/              # Vulkan wrappers
│   │   ├── Common.h
│   │   ├── Window.h
│   │   ├── VulkanContext.h
│   │   ├── SwapChain.h
│   │   ├── Buffer.h
│   │   ├── Image.h
│   │   ├── Descriptors.h
│   │   └── Pipeline.h
│   ├── Renderer/          # Rendering systems
│   │   ├── Camera.h
│   │   ├── Mesh.h
│   │   ├── Model.h
│   │   ├── Material.h
│   │   ├── Scene.h
│   │   ├── PBRRenderer.h
│   │   └── RayTracing.h
│   └── App/
│       └── Application.h
└── src/                    # Source files
    ├── main.cpp
    ├── Core/
    ├── Renderer/
    └── App/
```

## Architecture

### Core Module
- **VulkanContext**: Instance, device, queues setup
- **SwapChain**: Presentation management
- **Buffer/Image**: GPU resource wrappers
- **Pipeline**: Graphics/compute pipeline management
- **Descriptors**: Descriptor set/pool/layout management

### Renderer Module
- **Model**: GLTF/OBJ loading via tinygltf and Assimp
- **Mesh**: Vertex/index buffer management
- **Material**: PBR material parameters and textures
- **PBRRenderer**: Cook-Torrance BRDF implementation
- **RayTracing**: Acceleration structures and RT pipeline

## License

MIT License
