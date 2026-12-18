# WERE Engine

this is a c++ vulkan engine ive been working on but about 100% of the code is ai generated.&#x20;

it uses vulkan 1.3 and c++20 and currently has a pbr rasterizer, hardware ray tracing path tracer, svgf style denoiser, volumetric weather, a physically based night sky and spatial audio

the engine is still a work in progress. i'm only using sponza and the nvidia bistro scene for testing and development&#x20;

## what it can do

- pbr rendering
- hardware ray tracing path tracing
- svgf style denoising
- volumetric weather and clouds
- physically based sun, moon and night sky
- spatial audio
- volumetric fire and lighting
- hybrid renderer (in development)
- vulkan 1.3 rendering

ray tracing requires compatible hardware. the regular rasterizer can still be used without it

## building

you need windows, visual studio 2022 or newer, the c++ desktop development workload, vcpkg and a vulkan 1.3 compatible gpu

run `build.bat release` to build the project

scene assets are not included. you'll need to download the sponza and bistro scenes separately and put them in `assets/scenes`. without them it starts in a small fire demo

vcpkg can be in this folder or anywhere `VCPKG_ROOT` points

the full technical guide is in `docs/ENGINE_GUIDE.md`

## bugs and issues

this engine is still being worked on so bugs are expected

some features may not work correctly on every gpu or driver. rendering issues, crashes, visual glitches and performance problems may happen depending on the scene and hardware

if you find a bug, please include what gpu you're using, what scene you were running and what happened&#x20;

the denoiser the custom one is super shit mainly at night but isnt really bad during the day. i used dlss ray reconstruction for the denoiser but it has severe issues which that being it makes my gpu completely stop responding and idk why. &#x20;

## missing assets

some sounds and other assets aren't included in the repository

the engine will still run but certain sounds or features may be missing

## license

this project is licensed under the gpl v3, with an exception that allows combining it with nvidia dlss (see `LICENSE-EXCEPTION.md`)

third party assets and libraries have their own licenses. check the third party notices before using them&#x20;
