@echo off
rem Gets what is missing and builds Were Engine. Double-click it, or: build.bat [release|dev]  (default: release)
rem Everything it downloads goes into this folder (vcpkg\, sdk_downloads\).
rem WERE_NO_PAUSE=1 skips the questions and key presses (scripts).
setlocal
set "ROOT=%~dp0"
set "PRESET=%~1"
if "%PRESET%"=="" set "PRESET=release"
set "VCPKG_COMMIT=40e3fc79b577f7f60955249d249d85b54057d4a4"
set "DLSS_COMMIT=9981c6350dc58c0ce21f024fd65e31e851c31689"
echo.
echo === Were Engine: building (%PRESET%) ===
echo.

rem Windows allows 260 characters per path and the libraries need about 170 of them.
if "%ROOT:~80,1%"=="" goto path_ok
echo This folder's path is too long for Windows to build in:
echo     %ROOT%
echo Move the folder somewhere short, such as C:\were, and run build.bat again.
goto failed
:path_ok

rem ---- 1. the C++ compiler ----
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
call :find_vs
if defined VSINSTALL goto have_vs
echo The free Microsoft C++ Build Tools are needed and were not found (about 7 GB).
if defined WERE_NO_PAUSE goto no_vs
where winget >nul 2>nul
if errorlevel 1 goto no_vs
choice /C YN /M "Install them now from Microsoft"
if not "%ERRORLEVEL%"=="1" goto no_vs
winget install --id Microsoft.VisualStudio.2022.BuildTools -e --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
call :find_vs
if defined VSINSTALL goto have_vs
:no_vs
echo.
echo Install "Build Tools for Visual Studio" with "Desktop development with C++" from
echo     https://visualstudio.microsoft.com/downloads/
echo and run build.bat again.
goto failed
:have_vs
set "PATH=%PATH%;%ProgramFiles(x86)%\Microsoft Visual Studio\Installer"
call "%VSINSTALL%\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64 -no_logo
if errorlevel 1 goto failed
where cmake >nul 2>nul
if not errorlevel 1 goto have_cmake
echo CMake was not found. In the Visual Studio Installer, add "C++ CMake tools for Windows".
goto failed
:have_cmake

rem ---- 2. vcpkg, which builds the libraries ----
rem local.bat (not in git) may set WERE_VCPKG_ROOT to another full vcpkg checkout.
if exist "%ROOT%local.bat" call "%ROOT%local.bat"
set "VCPKG_ROOT=%ROOT%vcpkg"
if defined WERE_VCPKG_ROOT set "VCPKG_ROOT=%WERE_VCPKG_ROOT%"
if exist "%VCPKG_ROOT%\scripts\buildsystems\vcpkg.cmake" goto have_vcpkg
if defined WERE_VCPKG_ROOT echo WERE_VCPKG_ROOT is not a vcpkg checkout: %WERE_VCPKG_ROOT%
if defined WERE_VCPKG_ROOT goto failed
echo Downloading vcpkg from Microsoft...
set "ZIP=%ROOT%vcpkg-download.zip"
curl.exe -fL --retry 10 --retry-all-errors --retry-delay 3 -o "%ZIP%" "https://github.com/microsoft/vcpkg/archive/%VCPKG_COMMIT%.zip"
if errorlevel 1 goto no_download
"%SystemRoot%\System32\tar.exe" -xf "%ZIP%" -C "%ROOT%."
if errorlevel 1 goto no_download
del "%ZIP%"
move "%ROOT%vcpkg-%VCPKG_COMMIT%" "%ROOT%vcpkg" >nul
if errorlevel 1 goto failed
:have_vcpkg
if exist "%VCPKG_ROOT%\vcpkg.exe" goto have_vcpkg_exe
set TRIES=0
:bootstrap
set /a TRIES+=1
call "%VCPKG_ROOT%\bootstrap-vcpkg.bat" -disableMetrics
if exist "%VCPKG_ROOT%\vcpkg.exe" goto have_vcpkg_exe
if %TRIES% geq 10 goto no_download
echo Trying again...
ping -n 6 127.0.0.1 >nul
goto bootstrap
:have_vcpkg_exe

rem ---- 3. NVIDIA DLSS (optional, NVIDIA's own licence) ----
set "DLSS=%ROOT%sdk_downloads\dlss"
if exist "%DLSS%\lib\Windows_x86_64\rel\nvngx_dlssd.dll" goto dlss_done
if defined WERE_NO_PAUSE goto dlss_done
if not exist "%SystemRoot%\System32\nvidia-smi.exe" goto dlss_done
echo.
echo Optional: NVIDIA DLSS gives a much cleaner path traced picture on RTX cards (52 MB).
echo It is not open source. Its licence: https://github.com/NVIDIA/DLSS/blob/%DLSS_COMMIT%/LICENSE.txt
echo On some PCs DLSS has made the graphics driver stop responding. Were also works without it.
choice /C YN /T 60 /D N /M "Download DLSS and accept NVIDIA's licence"
if not "%ERRORLEVEL%"=="1" goto dlss_done
call :get_dlss
if not errorlevel 1 goto dlss_done
echo DLSS could not be downloaded. Building without it.
rmdir /s /q "%DLSS%" 2>nul
:dlss_done

rem ---- 4. build ----
echo.
echo Building. The first time also builds the libraries, which can take 10 to 30 minutes.
echo.
pushd "%ROOT%"
rem Downloads go through curl, which retries each file; vcpkg still checks every file's hash.
if not defined X_VCPKG_ASSET_SOURCES set "X_VCPKG_ASSET_SOURCES=clear;x-script,curl.exe -fsSL --connect-timeout 15 --retry 20 --retry-all-errors --retry-delay 2 {url} -o {dst}"
rem A dropped download stops the library step; what is finished is kept, so it is worth trying again.
set TRIES=0
:configure
set /a TRIES+=1
cmake --preset %PRESET% "-DVCPKG_INSTALL_OPTIONS=--x-buildtrees-root=%ROOT%b;--clean-buildtrees-after-build" %WERE_CMAKE_ARGS%
if not errorlevel 1 goto configured
if %TRIES% geq 10 goto failed_popd
findstr /i /c:"curl operation failed" /c:"Could not connect" /c:"Download failed" /c:"download from" "build\%PRESET%\vcpkg-manifest-install.log" >nul 2>nul
if errorlevel 1 goto failed_popd
echo.
echo A download dropped. Trying again (%TRIES%)...
ping -n 4 127.0.0.1 >nul
goto configure
:configured
cmake --build --preset %PRESET%
if errorlevel 1 goto failed_popd
popd
if exist "%ROOT%b" rmdir /s /q "%ROOT%b"
echo.
echo === Done ===
echo Program: %ROOT%build\%PRESET%\bin\sponza_renderer.exe
echo To play any time, double-click play.bat.
if defined WERE_NO_PAUSE exit /b 0
if /i not "%PRESET%"=="release" exit /b 0
echo.
echo Press any key to play now, or close this window.
pause >nul
call "%ROOT%play.bat"
exit /b 0

:no_download
echo.
echo A download failed. Check the internet connection and run build.bat again.
if exist "%ROOT%vcpkg-download.zip" del "%ROOT%vcpkg-download.zip"
goto failed
:failed_popd
popd
:failed
echo.
echo === The build did not finish. The message above says why. ===
if not defined WERE_NO_PAUSE pause
exit /b 1

:find_vs
set "VSINSTALL="
if not exist "%VSWHERE%" exit /b 0
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
exit /b 0

:get_dlss
set "FROM=https://raw.githubusercontent.com/NVIDIA/DLSS/%DLSS_COMMIT%"
for %%f in (LICENSE.txt lib/Windows_x86_64/x64/nvsdk_ngx_d.lib lib/Windows_x86_64/rel/nvngx_dlssd.dll) do curl.exe -fsSL --retry 10 --retry-all-errors --retry-delay 2 --create-dirs -o "%DLSS%/%%f" "%FROM%/%%f" || exit /b 1
curl.exe -fsSL --retry 10 --retry-all-errors --retry-delay 2 --create-dirs -o "%DLSS%/include/nvsdk_ngx.h" "%FROM%/include/nvsdk_ngx.h" || exit /b 1
for %%f in (defs defs_dlssd defs_dlssg defs_vk helpers helpers_cuda helpers_d3d helpers_dlssd helpers_dlssd_cuda helpers_dlssd_d3d helpers_dlssd_vk helpers_dlssg helpers_dlssg_d3d helpers_dlssg_vk helpers_vk loader params params_dlssd params_dlssg standalone_common standalone_cuda vk) do curl.exe -fsSL --retry 10 --retry-all-errors --retry-delay 2 -o "%DLSS%/include/nvsdk_ngx_%%f.h" "%FROM%/include/nvsdk_ngx_%%f.h" || exit /b 1
exit /b 0
