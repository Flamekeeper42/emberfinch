@echo off
rem SPDX-FileCopyrightText: 2026 St John Rutherford
rem SPDX-License-Identifier: Apache-2.0
setlocal EnableExtensions DisableDelayedExpansion

rem Defaults can be overridden through environment variables or positional args.
if not defined LLAMA_SERVER_EXE if defined LLAMA_BIN_DIR set "LLAMA_SERVER_EXE=%LLAMA_BIN_DIR%\llama-server.exe"
if not defined LLAMA_SERVER_EXE (
    echo Set LLAMA_SERVER_EXE to the full path of llama-server.exe.
    exit /b 2
)
if not defined API_HOST set "API_HOST=127.0.0.1"
if not defined API_PORT set "API_PORT=8081"
if not defined AGENT_MODEL_PROFILE set "AGENT_MODEL_PROFILE=auto"
if not defined AGENT_ROLE set "AGENT_ROLE=assistant"
if not defined AGENT_TOOLS set "AGENT_TOOLS=auto"
if not defined AGENT_HOST set "AGENT_HOST=127.0.0.1"
if not defined AGENT_PORT set "AGENT_PORT=8082"
if not defined AGENT_MODE set "AGENT_MODE=cli"
if not defined PYTHON_EXE if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_EXE=%~dp0.venv\Scripts\python.exe"
if not defined PYTHON_EXE set "PYTHON_EXE=python"
if not defined STARTUP_TIMEOUT set "STARTUP_TIMEOUT=90"

if not "%~1"=="" set "MODEL_PATH=%~1"
if not "%~2"=="" set "API_HOST=%~2"
if not "%~3"=="" set "API_PORT=%~3"
if not "%~4"=="" set "AGENT_MODE=%~4"
if not "%~5"=="" set "AGENT_PORT=%~5"

if not defined MODEL_PATH (
    echo Set MODEL_PATH or pass a GGUF path as the first argument.
    exit /b 2
)

if not defined LLAMA_BIN_DIR for %%I in ("%LLAMA_SERVER_EXE%") do set "LLAMA_BIN_DIR=%%~dpI"

if not exist "%LLAMA_SERVER_EXE%" (
    echo Could not find llama-server here:
    echo %LLAMA_SERVER_EXE%
    exit /b 1
)

if not exist "%MODEL_PATH%" (
    echo Could not find model here:
    echo %MODEL_PATH%
    exit /b 1
)

if not exist "%~dp0local_agent.py" (
    echo Could not find local_agent.py beside this launcher.
    exit /b 1
)

"%PYTHON_EXE%" --version >nul 2>&1
if errorlevel 1 (
    echo Could not run Python using: %PYTHON_EXE%
    exit /b 1
)

rem Derive a conservative context from the selected model unless explicitly set.
set "AGENT_MODEL_PATH=%MODEL_PATH%"
set "DETECTED_PROFILE="
set "MODEL_CONTEXT_LIMIT="
for /f "delims=" %%P in ('""%PYTHON_EXE%" "%~dp0model_profiles.py" --model "%MODEL_PATH%" --profile "%AGENT_MODEL_PROFILE%" --field key"') do set "DETECTED_PROFILE=%%P"
if not defined DETECTED_PROFILE (
    echo Could not resolve model profile "%AGENT_MODEL_PROFILE%".
    exit /b 2
)
if not defined CTX_SIZE for /f "delims=" %%C in ('""%PYTHON_EXE%" "%~dp0model_profiles.py" --model "%MODEL_PATH%" --profile "%AGENT_MODEL_PROFILE%" --field recommended_context"') do set "CTX_SIZE=%%C"
if not defined CTX_SIZE set "CTX_SIZE=4096"
for /f "delims=" %%L in ('""%PYTHON_EXE%" "%~dp0model_profiles.py" --model "%MODEL_PATH%" --profile "%AGENT_MODEL_PROFILE%" --field context_limit"') do set "MODEL_CONTEXT_LIMIT=%%L"
powershell -NoProfile -NonInteractive -Command ^
    "$ctx = 0; if (-not [int]::TryParse($env:CTX_SIZE, [ref]$ctx) -or $ctx -lt 512) { exit 1 }; $limit = 0; if ([int]::TryParse($env:MODEL_CONTEXT_LIMIT, [ref]$limit) -and $ctx -gt $limit) { exit 2 }; exit 0"
if errorlevel 2 (
    echo CTX_SIZE %CTX_SIZE% exceeds the %MODEL_CONTEXT_LIMIT%-token limit for %DETECTED_PROFILE%.
    exit /b 2
)
if errorlevel 1 (
    echo CTX_SIZE must be an integer of at least 512.
    exit /b 2
)
if not defined AGENT_CONTEXT_TOKENS set "AGENT_CONTEXT_TOKENS=%CTX_SIZE%"

if /i not "%AGENT_MODE%"=="cli" if /i not "%AGENT_MODE%"=="serve" if /i not "%AGENT_MODE%"=="check" (
    echo Invalid mode "%AGENT_MODE%". Use cli, serve, or check.
    exit /b 2
)

rem 0.0.0.0 is a bind address, not the preferred client destination.
set "BACKEND_HOST=%API_HOST%"
if "%BACKEND_HOST%"=="0.0.0.0" set "BACKEND_HOST=127.0.0.1"
set "AGENT_API_URL=http://%BACKEND_HOST%:%API_PORT%/completion"
set "LLAMA_HEALTH_URL=http://%BACKEND_HOST%:%API_PORT%/health"
set "LLAMA_PROPS_URL=http://%BACKEND_HOST%:%API_PORT%/props"

echo llama-server: %LLAMA_SERVER_EXE%
echo Model:       %MODEL_PATH%
echo Profile:     %DETECTED_PROFILE%
echo Backend:     %AGENT_API_URL%
echo Context:     %CTX_SIZE% tokens requested
echo Agent mode:  %AGENT_MODE%
if /i "%AGENT_MODE%"=="serve" echo Agent API:   http://%AGENT_HOST%:%AGENT_PORT%/chat

if /i "%AGENT_MODE%"=="check" (
    echo Configuration check passed.
    exit /b 0
)

rem Reuse an already-running healthy backend instead of opening a duplicate.
powershell -NoProfile -NonInteractive -Command ^
    "try { $response = Invoke-WebRequest -UseBasicParsing -Uri $env:LLAMA_HEALTH_URL -TimeoutSec 2; if ($response.StatusCode -eq 200) { exit 0 } } catch {}; exit 1" >nul 2>&1

if errorlevel 1 (
    echo Starting llama.cpp in a separate window...
    start "llama.cpp server" /D "%LLAMA_BIN_DIR%" "%LLAMA_SERVER_EXE%" -m "%MODEL_PATH%" --host "%API_HOST%" --port "%API_PORT%" -c "%CTX_SIZE%"
    if errorlevel 1 (
        echo Failed to launch llama-server.
        exit /b 1
    )

    echo Waiting up to %STARTUP_TIMEOUT% seconds for llama.cpp...
    powershell -NoProfile -NonInteractive -Command ^
        "$deadline = (Get-Date).AddSeconds([int]$env:STARTUP_TIMEOUT); while ((Get-Date) -lt $deadline) { try { $response = Invoke-WebRequest -UseBasicParsing -Uri $env:LLAMA_HEALTH_URL -TimeoutSec 2; if ($response.StatusCode -eq 200) { exit 0 } } catch {}; Start-Sleep -Seconds 1 }; exit 1"
    if errorlevel 1 (
        echo llama-server did not become healthy at %LLAMA_HEALTH_URL%
        exit /b 1
    )
) else (
    echo Reusing the llama.cpp server already listening on %API_PORT%.

    rem Never silently reuse a backend that has a different GGUF loaded.
    powershell -NoProfile -NonInteractive -Command ^
        "$props = Invoke-RestMethod -Uri $env:LLAMA_PROPS_URL -TimeoutSec 2; $active = [string]$props.model_path; if (-not [IO.Path]::IsPathRooted($active)) { $active = [IO.Path]::GetFullPath((Join-Path $env:LLAMA_BIN_DIR $active)) }; $wanted = [IO.Path]::GetFullPath($env:MODEL_PATH); if (-not [string]::Equals($active, $wanted, [StringComparison]::OrdinalIgnoreCase)) { Write-Host ('Active model:    ' + $active); Write-Host ('Requested model: ' + $wanted); exit 3 }"
    if errorlevel 1 (
        echo A different model is already active on port %API_PORT%.
        echo Stop that server or select another API_PORT before swapping models.
        exit /b 3
    )
)

rem Make the wrapper honor the active server context, including reused servers.
set "DETECTED_CTX="
for /f "delims=" %%C in ('powershell -NoProfile -NonInteractive -Command "try { $props = Invoke-RestMethod -Uri $env:LLAMA_PROPS_URL -TimeoutSec 2; $props.default_generation_settings.n_ctx } catch {}"') do set "DETECTED_CTX=%%C"
if defined DETECTED_CTX set "AGENT_CONTEXT_TOKENS=%DETECTED_CTX%"
if defined DETECTED_CTX echo Active context: %DETECTED_CTX% tokens

if /i "%AGENT_MODE%"=="serve" (
    "%PYTHON_EXE%" "%~dp0local_agent.py" --api-url "%AGENT_API_URL%" --serve --host "%AGENT_HOST%" --port "%AGENT_PORT%"
) else (
    "%PYTHON_EXE%" "%~dp0local_agent.py" --api-url "%AGENT_API_URL%"
)

set "AGENT_EXIT=%ERRORLEVEL%"
if not "%AGENT_EXIT%"=="0" echo Agent exited with code %AGENT_EXIT%.
exit /b %AGENT_EXIT%
