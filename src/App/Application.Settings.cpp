#include "App/Application.h"
#include "Renderer/Model.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <system_error>

namespace vkgltf {

namespace {

static std::filesystem::path findExistingPathUpwardsForSettings(const std::filesystem::path& relativePath) {
    std::error_code ec;
    std::filesystem::path cur = std::filesystem::current_path(ec);
    if (ec) {
        return {};
    }

    for (int i = 0; i < 10; ++i) {
        const std::filesystem::path candidate = cur / relativePath;
        if (std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
        ec.clear();

        if (!cur.has_parent_path()) {
            break;
        }

        const std::filesystem::path parent = cur.parent_path();
        if (parent == cur) {
            break;
        }
        cur = parent;
    }

    return {};
}

static std::filesystem::path findPreferredFluidX3DSkyboxForSettings() {
    // Prefer a local HDR environment first so IBL gets real float radiance
    // instead of being clamped to 1.0 like the legacy LDR PNG fallback.
    // All candidates are cwd-relative (resolved by walking upward); no
    // absolute / machine-specific paths.
    const std::array<std::filesystem::path, 4> candidates = {
        findExistingPathUpwardsForSettings(std::filesystem::path("assets") / "hdrs" / "table_mountain_1_puresky_4k.hdr"),
        findExistingPathUpwardsForSettings(std::filesystem::path("..") / "assets" / "hdrs" / "table_mountain_1_puresky_4k.hdr"),
        findExistingPathUpwardsForSettings(std::filesystem::path("../..") / "2D_Projects" / "FluidX3D" / "skybox" / "skybox8k.png"),
        findExistingPathUpwardsForSettings(std::filesystem::path("..") / "FluidX3D" / "skybox" / "skybox8k.png")
    };

    std::error_code ec;
    for (const auto& candidate : candidates) {
        if (candidate.empty()) {
            continue;
        }
        if (std::filesystem::exists(candidate, ec)) {
            return candidate;
        }
        ec.clear();
    }

    return {};
}

static std::string trimCopyForSettings(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        a++;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        b--;
    }
    return s.substr(a, b - a);
}

} // namespace

void Application::loadUserSettings() {
    try {
        const std::filesystem::path p = std::filesystem::current_path() / "user_settings.ini";
        std::ifstream in(p, std::ios::in | std::ios::binary);
        if (!in) return;

        m_modelMassByName.clear();

        std::string line;
        std::string section;
        while (std::getline(in, line)) {
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }

            const std::string t = trimCopyForSettings(line);
            if (t.empty()) continue;
            if (t[0] == '#' || t[0] == ';') continue;

            if (t.front() == '[' && t.back() == ']' && t.size() >= 2) {
                section = trimCopyForSettings(t.substr(1, t.size() - 2));
                continue;
            }

            const size_t eq = t.find('=');
            if (eq == std::string::npos) continue;

            const std::string key = trimCopyForSettings(t.substr(0, eq));
            const std::string val = trimCopyForSettings(t.substr(eq + 1));
            if (key.empty()) continue;

            if (section.empty()) {
                if (key == "skyboxUseDefault") {
                    m_skyboxUseDefault = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "skyboxEquirectFaceSize") {
                    try {
                        const unsigned long faceSize = std::stoul(val);
                        m_skyboxEquirectFaceSize = static_cast<uint32_t>(std::clamp(faceSize, 0ul, 8192ul));
                    } catch (...) {
                    }
                } else if (key == "skyboxManualIsPanorama") {
                    m_skyboxManualIsPanorama = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "skyboxPanoramaPath") {
                    auto& buf = m_skyboxPanoramaPath;
                    std::strncpy(buf.data(), val.c_str(), buf.size() - 1);
                    buf[buf.size() - 1] = '\0';
                } else if (key.rfind("skyboxFacePath", 0) == 0 && key.size() == 15) {
                    const char idxChar = key[14];
                    if (idxChar >= '0' && idxChar <= '5') {
                        const size_t idx = static_cast<size_t>(idxChar - '0');
                        auto& buf = m_skyboxFacePaths[idx];
                        std::strncpy(buf.data(), val.c_str(), buf.size() - 1);
                        buf[buf.size() - 1] = '\0';
                    }
                } else if (key.rfind("skyboxFaceRotation", 0) == 0 && key.size() == 19) {
                    const char idxChar = key[18];
                    if (idxChar >= '0' && idxChar <= '5') {
                        const size_t idx = static_cast<size_t>(idxChar - '0');
                        try {
                            const int rot = std::stoi(val);
                            m_skyboxFaceRotations[idx] = std::clamp(rot, 0, 3);
                        } catch (...) {
                        }
                    }
                } else if (key == "showMainPanel") {
                    m_showMainPanel = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "showModelStatePanel") {
                    m_showModelStatePanel = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "showInspectorPanel") {
                    m_showInspectorPanel = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "showModelPhysicsPanel") {
                    m_showModelPhysicsPanel = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "modelPhysicsBoundsAutoSync") {
                    m_modelPhysicsBoundsAutoSync = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "mainPanelWidth") {
                    try {
                        const float w = std::stof(val);
                        if (std::isfinite(w)) {
                            m_mainPanelWidth = std::max(260.0f, w);
                        }
                    } catch (...) {
                    }
                } else if (key == "inspectorWidth") {
                    try {
                        const float w = std::stof(val);
                        if (std::isfinite(w)) {
                            m_inspectorWidth = std::max(220.0f, w);
                        }
                    } catch (...) {
                    }
                } else if (key == "modelStateHeight") {
                    try {
                        const float h = std::stof(val);
                        if (std::isfinite(h)) {
                            m_modelStateHeight = std::max(120.0f, h);
                        }
                    } catch (...) {
                    }
                } else if (key == "cameraMoveMode") {
                    m_moveMode = (val == "1" || val == "true" || val == "True" || val == "TRUE");
                } else if (key == "cameraMoveSpeedMul") {
                    try {
                        const float v = std::stof(val);
                        if (std::isfinite(v)) {
                            m_cameraMoveSpeedMul = std::clamp(v, 0.01f, 100.0f);
                        }
                    } catch (...) {
                    }
                } else if (key == "cameraLookSpeedMul") {
                    try {
                        const float v = std::stof(val);
                        if (std::isfinite(v)) {
                            m_cameraLookSpeedMul = std::clamp(v, 0.01f, 100.0f);
                        }
                    } catch (...) {
                    }
                }
            } else if (section == "model_mass") {
                try {
                    const float mass = std::stof(val);
                    if (std::isfinite(mass) && mass > 0.0f) {
                        m_modelMassByName[key] = mass;
                    }
                } catch (...) {
                }
            }
        }
    } catch (...) {
    }
}

void Application::saveUserSettings() {
    try {
        const std::filesystem::path p = std::filesystem::current_path() / "user_settings.ini";
        std::ofstream out(p, std::ios::out | std::ios::binary | std::ios::trunc);
        if (!out) return;
        out << "skyboxUseDefault=" << (m_skyboxUseDefault ? 1 : 0) << "\n";
        out << "skyboxEquirectFaceSize=" << m_skyboxEquirectFaceSize << "\n";
        out << "skyboxManualIsPanorama=" << (m_skyboxManualIsPanorama ? 1 : 0) << "\n";
        {
            const char* p = m_skyboxPanoramaPath.data();
            if (p && std::strlen(p) > 0) {
                out << "skyboxPanoramaPath=" << p << "\n";
            }
        }
        for (size_t i = 0; i < 6; i++) {
            const char* p = m_skyboxFacePaths[i].data();
            if (p && std::strlen(p) > 0) {
                out << "skyboxFacePath" << i << "=" << p << "\n";
            }
            out << "skyboxFaceRotation" << i << "=" << std::clamp(m_skyboxFaceRotations[i], 0, 3) << "\n";
        }
        out << "showMainPanel=" << (m_showMainPanel ? 1 : 0) << "\n";
        out << "showModelStatePanel=" << (m_showModelStatePanel ? 1 : 0) << "\n";
        out << "showInspectorPanel=" << (m_showInspectorPanel ? 1 : 0) << "\n";
        out << "showModelPhysicsPanel=" << (m_showModelPhysicsPanel ? 1 : 0) << "\n";
        out << "modelPhysicsBoundsAutoSync=" << (m_modelPhysicsBoundsAutoSync ? 1 : 0) << "\n";
        out << "mainPanelWidth=" << m_mainPanelWidth << "\n";
        out << "inspectorWidth=" << m_inspectorWidth << "\n";
        out << "modelStateHeight=" << m_modelStateHeight << "\n";
        out << "cameraMoveMode=" << (m_moveMode ? 1 : 0) << "\n";
        out << "cameraMoveSpeedMul=" << m_cameraMoveSpeedMul << "\n";
        out << "cameraLookSpeedMul=" << m_cameraLookSpeedMul << "\n";

        if (!m_modelMassByName.empty()) {
            out << "\n";
            out << "[model_mass]\n";
            std::vector<std::pair<std::string, float>> items;
            items.reserve(m_modelMassByName.size());
            for (const auto& kv : m_modelMassByName) {
                items.push_back(kv);
            }
            std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            for (const auto& kv : items) {
                if (kv.first.empty()) continue;
                const float mass = kv.second;
                if (!std::isfinite(mass) || mass <= 0.0f) continue;
                out << kv.first << "=" << mass << "\n";
            }
        }
    } catch (...) {
    }
}

float Application::getModelMassSetting(const std::string& modelName, float fallback) const {
    if (modelName.empty()) return fallback;
    const auto it = m_modelMassByName.find(modelName);
    if (it == m_modelMassByName.end()) return fallback;
    return it->second;
}

void Application::setModelMassSetting(const std::string& modelName, float mass, bool save) {
    if (modelName.empty()) return;
    if (!std::isfinite(mass)) return;
    mass = std::max(1e-4f, mass);

    m_modelMassByName[modelName] = mass;
    for (auto& kv : m_modelPhysicsBodies) {
        Model* m = kv.first;
        if (!m) continue;
        if (m->getName() != modelName) continue;
        kv.second.mass = mass;
    }

    if (save) {
        saveUserSettings();
    }
}

void Application::applyModelMassDefaults(Model* model, ModelPhysicsBody& body) {
    if (!model) return;
    const std::string& name = model->getName();
    if (name.empty()) return;
    const auto it = m_modelMassByName.find(name);
    if (it == m_modelMassByName.end()) {
        if (!std::isfinite(body.mass) || body.mass <= 0.0f) {
            body.mass = 100.0f;
        }
        return;
    }
    const float mass = it->second;
    if (!std::isfinite(mass) || mass <= 0.0f) {
        body.mass = 100.0f;
        return;
    }
    body.mass = mass;
}

void Application::applyDefaultSkyboxPreset(bool queueLoad) {
    std::filesystem::path panoramaPath = findPreferredFluidX3DSkyboxForSettings();
    {
        std::filesystem::path cur = std::filesystem::current_path();
        for (int i = 0; i < 10; i++) {
            if (!panoramaPath.empty()) {
                break;
            }

            const std::filesystem::path candidateLegacy = cur / "assets" / "skybox1";
            if (std::filesystem::exists(candidateLegacy / "right.jpg") &&
                std::filesystem::exists(candidateLegacy / "left.jpg") &&
                std::filesystem::exists(candidateLegacy / "top.jpg") &&
                std::filesystem::exists(candidateLegacy / "bottom.jpg") &&
                std::filesystem::exists(candidateLegacy / "back.jpg") &&
                std::filesystem::exists(candidateLegacy / "front.jpg")) {
                for (size_t j = 0; j < 6; j++) {
                    m_pendingSkyboxLoad.faces[j].clear();
                    m_pendingSkyboxLoad.rotations[j] = 0;
                }
                const std::array<std::string, 6> faces = {
                    (candidateLegacy / "right.jpg").string(),
                    (candidateLegacy / "left.jpg").string(),
                    (candidateLegacy / "top.jpg").string(),
                    (candidateLegacy / "bottom.jpg").string(),
                    (candidateLegacy / "back.jpg").string(),
                    (candidateLegacy / "front.jpg").string(),
                };
                const std::array<int, 6> rots = {1, 3, 0, 2, 0, 2};
                for (size_t iFace = 0; iFace < 6; iFace++) {
                    auto& buf = m_skyboxFacePaths[iFace];
                    std::strncpy(buf.data(), faces[iFace].c_str(), buf.size() - 1);
                    buf[buf.size() - 1] = '\0';
                    m_skyboxFaceRotations[iFace] = rots[iFace];
                }
                if (queueLoad) {
                    m_pendingSkyboxLoad.panoramaPath.clear();
                    m_pendingSkyboxLoad.equirectFaceSize = 0u;
                    m_pendingSkyboxLoad.isEquirectangular = false;
                    for (size_t iFace = 0; iFace < 6; iFace++) {
                        m_pendingSkyboxLoad.faces[iFace] = faces[iFace];
                        m_pendingSkyboxLoad.rotations[iFace] = rots[iFace];
                    }
                    m_pendingSkyboxLoad.pending = true;
                }
                return;
            }

            if (!cur.has_parent_path()) break;
            cur = cur.parent_path();
        }
    }

    if (panoramaPath.empty()) {
        throw std::runtime_error("Default skybox not found (FluidX3D skybox8k.png or assets/skybox1)");
    }

    for (size_t i = 0; i < 6; i++) {
        auto& buf = m_skyboxFacePaths[i];
        std::strncpy(buf.data(), panoramaPath.string().c_str(), buf.size() - 1);
        buf[buf.size() - 1] = '\0';
        m_skyboxFaceRotations[i] = 0;
    }

    if (queueLoad) {
        m_pendingSkyboxLoad.panoramaPath = panoramaPath.string();
        m_pendingSkyboxLoad.equirectFaceSize = m_skyboxEquirectFaceSize;
        m_pendingSkyboxLoad.isEquirectangular = true;
        for (size_t i = 0; i < 6; i++) {
            m_pendingSkyboxLoad.faces[i].clear();
            m_pendingSkyboxLoad.rotations[i] = 0;
        }
        m_pendingSkyboxLoad.pending = true;
    }
}

void Application::cancelPendingStartupDefaultSkyboxWork() {
    m_pendingStartupDefaultSkyboxLoad = false;
    m_pendingStartupDefaultSkyboxDelayFrames = 0u;
    m_pendingStartupDefaultSkyboxQueued = false;
    m_pendingSkyboxLoad.equirectFaceSize = 0u;
}

bool Application::queueManualSkyboxLoad() {
    // Reset any prior queued load payload so stale fields don't leak across modes.
    m_pendingSkyboxLoad.panoramaPath.clear();
    m_pendingSkyboxLoad.equirectFaceSize = 0u;
    m_pendingSkyboxLoad.isEquirectangular = false;
    for (size_t i = 0; i < 6; i++) {
        m_pendingSkyboxLoad.faces[i].clear();
        m_pendingSkyboxLoad.rotations[i] = 0;
    }

    if (m_skyboxManualIsPanorama) {
        const char* p = m_skyboxPanoramaPath.data();
        if (!p || std::strlen(p) == 0) {
            m_skyboxError = "Panorama path is empty";
            return false;
        }
        std::error_code ec;
        if (!std::filesystem::exists(std::filesystem::path(p), ec)) {
            m_skyboxError = std::string("Panorama file not found: ") + p;
            return false;
        }
        m_pendingSkyboxLoad.panoramaPath = p;
        m_pendingSkyboxLoad.equirectFaceSize = m_skyboxEquirectFaceSize;
        m_pendingSkyboxLoad.isEquirectangular = true;
        m_pendingSkyboxLoad.pending = true;
        return true;
    }

    for (size_t i = 0; i < 6; i++) {
        const char* p = m_skyboxFacePaths[i].data();
        if (!p || std::strlen(p) == 0) {
            m_skyboxError = "All 6 cubemap face paths are required";
            return false;
        }
        m_pendingSkyboxLoad.faces[i] = p;
        m_pendingSkyboxLoad.rotations[i] = std::clamp(m_skyboxFaceRotations[i], 0, 3);
    }
    m_pendingSkyboxLoad.isEquirectangular = false;
    m_pendingSkyboxLoad.pending = true;
    return true;
}

} // namespace vkgltf
