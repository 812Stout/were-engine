# Dear ImGui Vulkan backend (vendored, unmodified)

`imgui_impl_vulkan.h` and `imgui_impl_vulkan.cpp` are copied verbatim from Dear ImGui
v1.93.0 (the same version vcpkg installs for the ImGui core library). License: MIT, see
`LICENSE.txt`.

Why vendored: vcpkg builds this backend against the Vulkan import library (`vulkan-1.lib`),
calling Vulkan through prototypes. This renderer loads Vulkan through volk, whose function
pointer globals share those names, so the prebuilt backend would link to the wrong symbols.
Compiled here with `IMGUI_IMPL_VULKAN_USE_VOLK`, it calls Vulkan through volk instead.

When updating the vcpkg `imgui` port, copy these two files from the matching release.
