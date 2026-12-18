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

## how to play it

1. click the green **code** button, then **download zip**, and unzip it somewhere short like `C:\were`
2. double click `build.bat` and wait. it downloads and builds everything it needs into that folder
3. press a key when it says done. after that just double click `play.bat`

the first build can take 10 to 30 minutes. you need windows 10 or 11, internet, about 15 gb free and a vulkan 1.3 gpu. if you don't have the free microsoft c++ build tools it asks to install them

if you have an nvidia card it also asks if you want dlss. that's optional and has nvidia's own license

`play.bat pt` turns on path tracing, which needs a ray tracing gpu

controls: wasd to walk, mouse to look, shift to sprint, ctrl to crouch, space to jump, f10 for the settings menu, esc to free the mouse (esc again quits)

it starts in a small fire demo. the sponza and bistro scenes are not included, download them separately and put them in `assets/scenes`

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
