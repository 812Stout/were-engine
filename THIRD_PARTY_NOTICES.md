# Third-party notices

Were Engine's own source code is licensed under the GNU General Public License v3.0
(see `LICENSE`), with an additional permission for NVIDIA DLSS (`LICENSE-EXCEPTION.md`). The components
below keep their own licences.

## Code included in this repository

| Component | Location | Licence |
|---|---|---|
| Dear ImGui Vulkan backend (unmodified) | `third_party/imgui_backends/` | MIT, Copyright (c) 2014-2026 Omar Cornut (`third_party/imgui_backends/LICENSE.txt`) |
| NanoVDB (headers, unmodified) | `third_party/nanovdb/` | Copyright Contributors to the OpenVDB Project; Apache-2.0 (`third_party/nanovdb/LICENSE`) |

## Libraries fetched at build time (vcpkg, not stored in this repository)

| Library | Licence |
|---|---|
| Vulkan-Headers | Apache-2.0 / MIT |
| Vulkan-ValidationLayers (copied next to the executable by the build) | Apache-2.0 |
| volk | MIT |
| Vulkan Memory Allocator | MIT |
| GLFW | zlib |
| GLM | MIT (or the Happy Bunny License) |
| cgltf | MIT |
| stb (stb_image, stb_image_write, ...) | MIT or public domain (Unlicense) |
| glslang (shader compiler, build-time tool) | BSD-3-Clause and other permissive licences |
| Dear ImGui | MIT |
| miniaudio | public domain (Unlicense) or MIT-0 |
| OpenFBX | MIT |

Each library's full licence text is installed by vcpkg under
`vcpkg_installed/<triplet>/share/<library>/copyright`.

## Assets included in this repository

### Audio (`assets/audio/`)
All from [Freesound](https://freesound.org). Licences were checked on each sound's page.

| File | Author | Freesound page | Licence |
|---|---|---|---|
| `ambience/birds/680163__3to1video__...indiana.wav` | 3to1video | https://freesound.org/s/680163/ | CC0 1.0 |
| `ambience/birds/680165__3to1video__...indiana.wav` | 3to1video | https://freesound.org/s/680165/ | CC0 1.0 |
| `ambience/door/537737__steeltowngaming__closet-door-close-01.wav` | steeltowngaming | https://freesound.org/s/537737/ | CC0 1.0 |
| `ambience/rain/238806__onesoundtorulethemall__thunder8.wav` | OneSoundToRuleThemAll | https://freesound.org/s/238806/ | **CC BY 4.0**: "Thunder8.wav" by OneSoundToRuleThemAll, https://creativecommons.org/licenses/by/4.0/ (unmodified) |
| `ambience/rain/571551__fartmuffin__water-flowing-from-a-pipe-into-the-sewer.mp3` | FartMuffin | https://freesound.org/s/571551/ | CC0 1.0 |
| `ambience/rain/652690__ayadrevis__thunder-strike.ogg` | AyaDrevis | https://freesound.org/s/652690/ | CC0 1.0 |
| `ambience/rain/700358__sagamusix__rain-and-thunder-ambience.flac` | sagamusix | https://freesound.org/s/700358/ | CC0 1.0 |
| `ambience/rain/744722__emulius__thunder-07.wav` | Emulius | https://freesound.org/s/744722/ | CC0 1.0 |
| `ambience/rain/877125__adamdavidsmith__ambience_rain_thunder.wav` | adamdavidsmith | https://freesound.org/s/877125/ | CC0 1.0 |
| `character/clothing/566193__njjjjjjjjjjjjjjjjjjjjjjjj__clothes-rustles-3-sounds-in-one-sound-2.wav` | njjjjjjjjjjjjjjjjjjjjjjjj | https://freesound.org/s/566193/ | CC0 1.0 (the uploader's description also asks for credit to "Arrowhead Productions", given here) |

Recorded by the Were Engine author and covered by the project licence:
`ambience/rain/water-in-sewer-6.wav`, `ambience/wind/windblowinginmic.mp3`, `ambience/wind/windblowinginmic2.mp3`.

### Sky (`assets/sky/`)
| File | Source | Licence |
|---|---|---|
| `milky way/starmap_2020_4k.exr` | NASA Scientific Visualization Studio, *Deep Star Maps 2020* (https://svs.gsfc.nasa.gov/4851) | NASA media, not copyrighted in the US; credit: NASA/Goddard Space Flight Center Scientific Visualization Studio. Gaia DR2: ESA/Gaia/DPAC |
| `moon/lroc_color_16bit_srgb_4k.tif`, `moon/ldem_16.tif` | NASA SVS *CGI Moon Kit* (https://svs.gsfc.nasa.gov/4720), LRO LROC WAC / LOLA data | NASA media, not copyrighted in the US; credit: NASA's Scientific Visualization Studio |
| `generated/*.bin` | Produced by `tools/sky_assets` from the files above and the Yale Bright Star Catalogue, 5th revised ed. (Hoffleit & Warren, public-domain catalogue data) | as their sources |

NASA's use of its imagery does not imply NASA endorsement of this project.

### Everything else under `assets/`
Weather presets, audio/weather configuration, benchmark camera paths and the generated test
scenes (`assets/test_scenes/`, made by `tools/make_*_test_scene.py`) are part of Were Engine
and are covered by the project licence.
