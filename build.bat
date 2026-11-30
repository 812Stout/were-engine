@echo off
rem Configure + build with the Visual Studio toolchain (bundled CMake and Ninja).
rem Usage: build.bat [dev|release]      (default: dev)
setlocal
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

pushd "%~dp0"
cmake --preset %PRESET%
if errorlevel 1 ( popd & exit /b 1 )
cmake --build --preset %PRESET%
set RESULT=%ERRORLEVEL%
popd
exit /b %RESULT%
