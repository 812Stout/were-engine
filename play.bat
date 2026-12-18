@echo off
rem Starts Were Engine.   play.bat        standard renderer
rem                       play.bat pt     path tracing (needs a ray tracing graphics card)
rem Anything after that is passed on, for example: play.bat pt --weather thunderstorm
setlocal
set "EXE=%~dp0build\release\bin\sponza_renderer.exe"
if exist "%EXE%" goto run
echo Were Engine is not built yet. Run build.bat first.
pause
exit /b 1
:run
set "MODE=raster"
if /i "%~1"=="pt" set "MODE=pt"
set "REST=%*"
if /i "%~1"=="pt" set "REST=%REST:~2%"
if /i "%~1"=="raster" set "REST=%REST:~6%"
start "Were Engine" "%EXE%" --render-mode %MODE% --camera 0 --explore --weather golden_hour_cumulonimbus %REST%
