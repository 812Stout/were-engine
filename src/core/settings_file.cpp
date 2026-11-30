#include "core/settings_file.h"

#include "core/log.h"

#include <algorithm>
#include <charconv>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace core {

namespace {

std::string trim(const std::string& text) {
    const size_t begin = text.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return {};
    const size_t end = text.find_last_not_of(" \t\r\n");
    return text.substr(begin, end - begin + 1);
}

bool parseFloat(const std::string& text, float& out) {
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, out);
    return result.ec == std::errc() && result.ptr == last;
}

bool parseInt(const std::string& text, int& out) {
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, out);
    return result.ec == std::errc() && result.ptr == last;
}

std::string formatFloat(float value) {
    char buffer[32];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value);
    return std::string(buffer, result.ptr);
}

} // namespace

bool SettingsFile::parseUint(const std::string& text, uint32_t& out) {
    const char* first = text.data();
    const char* last = text.data() + text.size();
    const auto result = std::from_chars(first, last, out);
    return result.ec == std::errc() && result.ptr == last;
}

void SettingsFile::addCustom(const std::string& key, std::function<std::string()> write,
                             std::function<bool(const std::string&)> read) {
    m_entries.push_back({key, std::move(write), std::move(read)});
}

void SettingsFile::add(const std::string& key, bool* value) {
    addCustom(
        key, [value] { return std::string(*value ? "true" : "false"); },
        [value](const std::string& text) {
            if (text == "true" || text == "1") *value = true;
            else if (text == "false" || text == "0") *value = false;
            else return false;
            return true;
        });
}

void SettingsFile::add(const std::string& key, int* value, int minValue, int maxValue) {
    addCustom(
        key, [value] { return std::to_string(*value); },
        [value, minValue, maxValue](const std::string& text) {
            int parsed = 0;
            if (!parseInt(text, parsed)) return false;
            *value = std::clamp(parsed, minValue, maxValue);
            return true;
        });
}

void SettingsFile::add(const std::string& key, uint32_t* value, uint32_t minValue, uint32_t maxValue) {
    addCustom(
        key, [value] { return std::to_string(*value); },
        [value, minValue, maxValue](const std::string& text) {
            uint32_t parsed = 0;
            if (!parseUint(text, parsed)) return false;
            *value = std::clamp(parsed, minValue, maxValue);
            return true;
        });
}

void SettingsFile::add(const std::string& key, float* value, float minValue, float maxValue) {
    addCustom(
        key, [value] { return formatFloat(*value); },
        [value, minValue, maxValue](const std::string& text) {
            float parsed = 0.0f;
            if (!parseFloat(text, parsed)) return false;
            *value = std::clamp(parsed, minValue, maxValue);
            return true;
        });
}

void SettingsFile::add(const std::string& key, glm::vec3* value) {
    addCustom(
        key, [value] { return formatFloat(value->x) + " " + formatFloat(value->y) + " " + formatFloat(value->z); },
        [value](const std::string& text) {
            std::istringstream stream(text);
            std::string parts[3];
            glm::vec3 parsed;
            for (int i = 0; i < 3; ++i)
                if (!(stream >> parts[i]) || !parseFloat(parts[i], parsed[i])) return false;
            *value = parsed;
            return true;
        });
}

bool SettingsFile::load(const std::filesystem::path& path) {
    std::ifstream file(path);
    if (!file) return false;
    std::string line;
    uint32_t lineNumber = 0, applied = 0;
    while (std::getline(file, line)) {
        ++lineNumber;
        line = trim(line);
        if (line.empty() || line[0] == '#' || line[0] == ';') continue;
        const size_t equals = line.find('=');
        if (equals == std::string::npos) {
            LOG_WARN("settings", "{}:{}: expected 'key = value'", path.filename().string(), lineNumber);
            continue;
        }
        const std::string key = trim(line.substr(0, equals));
        const std::string value = trim(line.substr(equals + 1));
        const auto entry = std::find_if(m_entries.begin(), m_entries.end(), [&](const Entry& e) { return e.key == key; });
        if (entry == m_entries.end()) {
            LOG_WARN("settings", "{}:{}: unknown setting '{}' ignored", path.filename().string(), lineNumber, key);
            continue;
        }
        if (!entry->read(value)) {
            LOG_WARN("settings", "{}:{}: invalid value '{}' for '{}' ignored", path.filename().string(), lineNumber, value,
                     key);
            continue;
        }
        ++applied;
    }
    LOG_INFO("settings", "Loaded {} settings from '{}'", applied, path.string());
    return true;
}

bool SettingsFile::save(const std::filesystem::path& path) const {
    // Write to a temporary file first so a crash mid-write cannot corrupt the existing file.
    const std::filesystem::path temp = path.string() + ".tmp";
    {
        std::ofstream file(temp, std::ios::trunc);
        if (!file) {
            LOG_ERROR("settings", "Cannot write settings file '{}'", temp.string());
            return false;
        }
        file << "# Sponza Renderer settings (written by the application; F10 > Save, or on exit)\n";
        for (const Entry& entry : m_entries) file << entry.key << " = " << entry.write() << "\n";
        if (!file) {
            LOG_ERROR("settings", "Failed while writing '{}'", temp.string());
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(temp, path, ec);
    if (ec) {
        LOG_ERROR("settings", "Cannot replace '{}': {}", path.string(), ec.message());
        return false;
    }
    LOG_INFO("settings", "Saved {} settings to '{}'", m_entries.size(), path.string());
    return true;
}

} // namespace core
