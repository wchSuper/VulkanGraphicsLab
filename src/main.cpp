#include "App/Application.h"
#include <iostream>
#include <string>

int main(int argc, char* argv[]) {
    try {
        vkgltf::Application app(2560, 1600, "VulkanGraphicsLab");

        if (argc > 1) {
            const std::string arg = argv[1];
            if (arg == "--preview-scene1-rock") {
                app.loadScene1RockPreview();
            } else if (arg == "--scene1") {
                app.loadScene1Preset();
            } else if (arg.size() >= 5 && arg.substr(arg.size() - 5) == ".json") {
                app.loadScenePreset(arg);
            } else {
                app.loadModel(arg);
            }
        }

        app.run();
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
