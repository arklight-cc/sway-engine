@echo off
rem Builds ggml.  usage: scripts\build_ggml.bat all   (out: %SWAY_DATA%\build\ggml-all)
rem env: EXTRA = more CMake options, e.g. -DGGML_VULKAN=ON (needs the Vulkan SDK; -DGGML_CUDA=ON needs CUDA); SWAY_DATA (data), GGML_SRC, JOBS (8), VCVARS as in ggml\build.bat
setlocal
if not defined VCVARS set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if exist "%VCVARS%" call "%VCVARS%" >nul
if not defined SWAY_DATA set "SWAY_DATA=%~dp0..\data"
if not defined GGML_SRC set "GGML_SRC=%SWAY_DATA%\dl\ggml-1.3.0\ggml-1.3.0"
if not defined JOBS set JOBS=8
set "B=%SWAY_DATA%\build\ggml-%1"
cmake -S "%GGML_SRC%" -B "%B%" -G "Visual Studio 17 2022" -A x64 -DGGML_BUILD_TESTS=OFF -DGGML_BUILD_EXAMPLES=OFF -DGGML_OPENMP=ON -DGGML_NATIVE=ON %EXTRA% || exit /b 1
cmake --build "%B%" --config Release -j %JOBS% || exit /b 1
echo BUILD_OK %1
