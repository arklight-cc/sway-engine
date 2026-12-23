@echo off
rem Builds omni_ggml.exe and omni_lib.dll (C API for the Rust engine) against the prebuilt ggml (scripts/build_ggml.bat all) and copies the ggml DLLs next to them.
rem env: SWAY_DATA (data), GGML_SRC (ggml v1.3.0 source, %SWAY_DATA%\dl\ggml-1.3.0\ggml-1.3.0), JOBS (8), VCVARS (vcvars64.bat).  out: %SWAY_DATA%\build\omni_ggml\Release
setlocal
if not defined VCVARS set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if exist "%VCVARS%" call "%VCVARS%" >nul
if not defined SWAY_DATA set "SWAY_DATA=%~dp0..\data"
if not defined GGML_SRC set "GGML_SRC=%SWAY_DATA%\dl\ggml-1.3.0\ggml-1.3.0"
if not defined JOBS set JOBS=8
set "GB=%SWAY_DATA%\build\ggml-all"
set "OUT=%SWAY_DATA%\build\omni_ggml"
cmake -S "%~dp0." -B "%OUT%" -G "Visual Studio 17 2022" -A x64 "-DGGML_SRC=%GGML_SRC:\=/%" "-DGGML_BUILD=%GB:\=/%" || exit /b 1
cmake --build "%OUT%" --config Release -j %JOBS% || exit /b 1
copy /y "%GB%\bin\Release\*.dll" "%OUT%\Release\" >nul || exit /b 1
echo BUILD_OK
