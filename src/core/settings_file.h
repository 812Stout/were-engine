// Persistent settings: a flat "key = value" text file bound to variables in memory.
//
// Each setting is registered once with a key and a pointer to the variable it mirrors;
// load() parses the file into the variables, save() writes them out. Unknown keys and values
// that do not parse are reported and skipped, so an old or hand-edited file never prevents
// start-up.
#pragma once

#include <glm/glm.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace core {

class SettingsFile {
public:
    void add(const std::string& key, bool* value);
    void add(const std::string& key, int* value, int minValue, int maxValue);
    void add(const std::string& key, uint32_t* value, uint32_t minValue, uint32_t maxValue);
    void add(const std::string& key, float* value, float minValue, float maxValue);
    void add(const std::string& key, glm::vec3* value);

    // Enums are stored by their numeric value; values outside [0, count) are rejected.
    template <typename E>
        requires std::is_enum_v<E>
    void addEnum(const std::string& key, E* value, uint32_t count) {
        addCustom(
            key, [value] { return std::to_string(static_cast<uint32_t>(*value)); },
            [value, count](const std::string& text) {
                uint32_t parsed = 0;
                if (!parseUint(text, parsed) || parsed >= count) return false;
                *value = static_cast<E>(parsed);
                return true;
            });
    }

    // Returns false if the file could not be read (missing files are not an error to callers
    // that treat the defaults as the starting point).
    bool load(const std::filesystem::path& path);
    bool save(const std::filesystem::path& path) const;

    size_t size() const { return m_entries.size(); }

private:
    struct Entry {
        std::string key;
        std::function<std::string()> write;
        std::function<bool(const std::string&)> read;
    };
    void addCustom(const std::string& key, std::function<std::string()> write,
                   std::function<bool(const std::string&)> read);
    static bool parseUint(const std::string& text, uint32_t& out);

    std::vector<Entry> m_entries;
};

} // namespace core
