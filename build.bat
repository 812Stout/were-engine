@echo off
rem Configure + build with the Visual Studio toolchain (bundled CMake and Ninja).
rem Usage: build.bat [dev|release]      (default: dev)
setlocal
rem vcpkg: a copy in this folder, or the VCPKG_ROOT environment variable (local.bat, not in git, may set it).
if exist "%~dp0local.bat" call "%~dp0local.bat"
if exist "%~dp0vcpkg\scripts\buildsystems\vcpkg.cmake" set VCPKG_ROOT=%~dp0vcpkg
if not exist "%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" (
    echo vcpkg not found. Clone https://github.com/microsoft/vcpkg into this folder, or set VCPKG_ROOT.
    exit /b 1
)
set WERE_VCPKG=%VCPKG_ROOT%
set PRESET=%1
if "%PRESET%"=="" set PRESET=dev

set VSWHERE="%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist %VSWHERE% (
    echo vswhere.exe not found - is Visual Studio installed?
    exit /b 1
)
for /f "usebackq tokens=*" %%i in (`%VSWHERE% -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set VSINSTALL=%%i
if "%VSINSTALL%"=="" (
    echo No Visual Studio installation with the C++ toolset was found.
    exit /b 1
)
call "%VSINSTALL%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -no_logo
if errorlevel 1 exit /b 1

rem The Visual Studio prompt replaces VCPKG_ROOT with its own copy.
set VCPKG_ROOT=%WERE_VCPKG%
pushd "%~dp0"
cmake --preset %PRESET% %WERE_CMAKE_ARGS%
if errorlevel 1 ( popd & exit /b 1 )
cmake --build --preset %PRESET%
set RESULT=%ERRORLEVEL%
popd
exit /b %RESULT%
