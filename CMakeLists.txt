cmake_minimum_required(VERSION 3.20)
project(VulkanGraphicsLab VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_INSTALL_SYSTEM_RUNTIME_DESTINATION .)
set(CMAKE_INSTALL_UCRT_LIBRARIES TRUE)
set(CMAKE_INSTALL_MFC_LIBRARIES FALSE)

include(InstallRequiredSystemLibraries)

# Build type
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)

# Find Vulkan from VULKAN_SDK environment variable
set(VULKAN_SDK $ENV{VULKAN_SDK})
if(NOT VULKAN_SDK)
    message(FATAL_ERROR "VULKAN_SDK environment variable not set!")
endif()

set(Vulkan_INCLUDE_DIR "${VULKAN_SDK}/Include")
set(Vulkan_LIBRARY "${VULKAN_SDK}/Lib/vulkan-1.lib")
find_package(Vulkan REQUIRED)

message(STATUS "Vulkan SDK: ${VULKAN_SDK}")
message(STATUS "Vulkan Include: ${Vulkan_INCLUDE_DIR}")

# GLM from Vulkan SDK (new Vulkan SDK includes GLM)
add_library(glm INTERFACE)
target_include_directories(glm INTERFACE "${VULKAN_SDK}/Include")

# GLFW
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(3rdparty/glfw)

# tinyobjloader (header only, for OBJ loading)
add_library(tinyobjloader INTERFACE)
target_include_directories(tinyobjloader INTERFACE ${CMAKE_SOURCE_DIR}/3rdparty/tinyobjloader)

# stb_image (header only)
add_library(stb_image INTERFACE)
target_include_directories(stb_image INTERFACE ${CMAKE_SOURCE_DIR}/3rdparty/stb)

# tinygltf (header only)
add_library(tinygltf INTERFACE)
target_include_directories(tinygltf INTERFACE ${CMAKE_SOURCE_DIR}/3rdparty/tinygltf)


# ImGui
set(IMGUI_DIR ${CMAKE_SOURCE_DIR}/3rdparty/imgui)
add_library(imgui STATIC
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_demo.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_vulkan.cpp
)
target_include_directories(imgui PUBLIC ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_link_libraries(imgui PUBLIC glfw Vulkan::Vulkan)

# Collect source files
file(GLOB_RECURSE SOURCES
    CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/src/*.cpp
)

file(GLOB_RECURSE HEADERS
    CONFIGURE_DEPENDS
    ${CMAKE_SOURCE_DIR}/include/*.h
    ${CMAKE_SOURCE_DIR}/include/*.hpp
)

# Main executable
add_executable(${PROJECT_NAME} ${SOURCES} ${HEADERS})

source_group(TREE ${CMAKE_SOURCE_DIR} PREFIX "" FILES ${SOURCES} ${HEADERS})

target_include_directories(${PROJECT_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${Vulkan_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME} PRIVATE
    Vulkan::Vulkan
    glfw
    glm
    tinyobjloader
    stb_image
    tinygltf
    imgui
)

# Shader compilation
find_program(GLSLC glslc HINTS $ENV{VULKAN_SDK}/Bin)

set(SHADER_SOURCE_DIR ${CMAKE_SOURCE_DIR}/shaders)
set(SHADER_BINARY_DIR ${CMAKE_BINARY_DIR}/shaders)

file(GLOB_RECURSE SHADERS
    CONFIGURE_DEPENDS
    ${SHADER_SOURCE_DIR}/*.vert
    ${SHADER_SOURCE_DIR}/*.frag
    ${SHADER_SOURCE_DIR}/*.comp
    ${SHADER_SOURCE_DIR}/*.rgen
    ${SHADER_SOURCE_DIR}/*.rmiss
    ${SHADER_SOURCE_DIR}/*.rchit
)

list(APPEND SHADERS
    ${SHADER_SOURCE_DIR}/fluid/mc_density.comp
    ${SHADER_SOURCE_DIR}/fluid/mc_reset_args.comp
    ${SHADER_SOURCE_DIR}/fluid/mc_triangulate_tetra.comp
    ${SHADER_SOURCE_DIR}/fluid/mc_finalize_args.comp
    ${SHADER_SOURCE_DIR}/fluid/mc_mesh.vert
    ${SHADER_SOURCE_DIR}/fluid/mc_mesh.frag
    ${SHADER_SOURCE_DIR}/fluid/pbf_anisotropic.comp
    ${SHADER_SOURCE_DIR}/fluid/ssfr_particles_ani.vert
    ${SHADER_SOURCE_DIR}/fluid/ssfr_particles_ani_mrt.frag
)
list(REMOVE_DUPLICATES SHADERS)

file(GLOB_RECURSE SHADER_INCLUDES
    CONFIGURE_DEPENDS
    ${SHADER_SOURCE_DIR}/*.glsl
)

list(FILTER SHADERS EXCLUDE REGEX "computecloth_implicit\\.comp$")
list(FILTER SHADERS EXCLUDE REGEX "ssfr_particles\\.frag$")
list(FILTER SHADERS EXCLUDE REGEX "ssfr_particles_depth\\.frag$")
list(FILTER SHADERS EXCLUDE REGEX "ssfr_particles_thickness\\.frag$")
list(FILTER SHADERS EXCLUDE REGEX "ssfr_thickness_filter\\.comp$")
list(FILTER SHADERS EXCLUDE REGEX "[/\\\\]shaders[/\\\\](fullscreen\\.vert|fullscreen\\.frag|present_scene\\.frag|skybox\\.vert|skybox\\.frag|shadow_map\\.vert|shadow_map\\.frag|axis_gizmo\\.vert|axis_gizmo\\.frag|light_gizmo\\.vert|light_gizmo\\.frag|sdf_bounds\\.vert|sdf_bounds\\.frag)$")
list(FILTER SHADERS EXCLUDE REGEX "[/\\\\]shaders[/\\\\](pbr\\.vert|pbr\\.frag|pbr_glass\\.vert|pbr_glass\\.frag|raytracing\\.comp|raytrace\\.rgen|raytrace\\.rmiss|raytrace\\.rchit|scene_copy_sdf_shadow\\.frag)$")

target_sources(${PROJECT_NAME} PRIVATE ${SHADERS})
source_group(TREE ${CMAKE_SOURCE_DIR} PREFIX "" FILES ${SHADERS})

file(MAKE_DIRECTORY ${SHADER_BINARY_DIR})

foreach(SHADER ${SHADERS})
    file(RELATIVE_PATH SHADER_REL_PATH ${SHADER_SOURCE_DIR} ${SHADER})
    set(SHADER_OUTPUT ${SHADER_BINARY_DIR}/${SHADER_REL_PATH}.spv)
    get_filename_component(SHADER_OUTPUT_DIR ${SHADER_OUTPUT} DIRECTORY)
    add_custom_command(
        OUTPUT ${SHADER_OUTPUT}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${SHADER_OUTPUT_DIR}
        COMMAND ${GLSLC} --target-env=vulkan1.3 -I${SHADER_SOURCE_DIR} -o ${SHADER_OUTPUT} ${SHADER}
        DEPENDS ${SHADER} ${SHADER_INCLUDES}
        COMMENT "Compiling ${SHADER_REL_PATH}"
    )
    list(APPEND SHADER_OUTPUTS ${SHADER_OUTPUT})
endforeach()

add_custom_target(Shaders ALL DEPENDS ${SHADER_OUTPUTS})
add_dependencies(${PROJECT_NAME} Shaders)

# Copy assets to build directory
add_custom_target(CopyRuntimeAssets ALL
    COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_BINARY_DIR}/assets
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/assets ${CMAKE_BINARY_DIR}/assets
)
add_dependencies(${PROJECT_NAME} CopyRuntimeAssets)

# Copy shaders to build directory
add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${SHADER_BINARY_DIR} $<TARGET_FILE_DIR:${PROJECT_NAME}>/shaders
)

add_custom_command(TARGET ${PROJECT_NAME} POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory $<TARGET_FILE_DIR:${PROJECT_NAME}>/assets
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_SOURCE_DIR}/assets $<TARGET_FILE_DIR:${PROJECT_NAME}>/assets
)

# Platform specific settings
if(WIN32)
    target_compile_definitions(${PROJECT_NAME} PRIVATE
        VK_USE_PLATFORM_WIN32_KHR
        NOMINMAX
        WIN32_LEAN_AND_MEAN
    )
endif()

install(TARGETS ${PROJECT_NAME}
    RUNTIME DESTINATION .
)

install(DIRECTORY ${CMAKE_SOURCE_DIR}/assets
    DESTINATION .
)

install(DIRECTORY ${SHADER_BINARY_DIR}/
    DESTINATION shaders
)

if(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS)
    install(PROGRAMS ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS}
        DESTINATION .
    )
endif()

set(CPACK_PACKAGE_NAME ${PROJECT_NAME})
set(CPACK_PACKAGE_VENDOR "Cascade")
set(CPACK_PACKAGE_VERSION ${PROJECT_VERSION})
set(CPACK_PACKAGE_FILE_NAME "${PROJECT_NAME}-${PROJECT_VERSION}-windows")
set(CPACK_GENERATOR "ZIP")

include(CPack)

