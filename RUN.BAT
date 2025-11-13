@echo off
setlocal

rem ---- 콘솔/입출력 UTF-8 ----
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "TRANSFORMERS_OFFLINE=1"
set "CHROMA_TELEMETRY=False"

rem ---- 배치파일 폴더로 이동 ----
pushd "%~dp0"

rem ---- WinPython 경로 ----
set "WPPY=%~dp0win_python\win_python_64_31140_dot\python-3.11.4.amd64\python.exe"

rem ---- 없으면 추가 탐색 시도 ----
if not exist "%WPPY%" (
  for /f "delims=" %%F in ('dir /b /s "%~dp0win_python\win_python_64_31140_dot\python.exe" 2^>nul') do (
    set "WPPY=%%~fF"
    goto :found
  )
  for /f "delims=" %%F in ('dir /b /s "%~dp0win_python\python-3.11*.amd64\python.exe" 2^>nul') do (
    set "WPPY=%%~fF"
    goto :found
  )
)

:found
if not exist "%WPPY%" (
  echo [에러] python.exe를 찾을 수 없습니다.
  echo [확인] 현재 폴더: "%cd%"
  echo [확인] 예상 경로: "%~dp0win_python\win_python_64_31140_dot\python-3.11.4.amd64\python.exe"
  echo [힌트] win_python 폴더 구조를 확인하세요.
  echo.
  echo 엔터를 누르면 창이 닫힙니다.
  pause >nul
  exit /b 1
)

echo [INFO] Python: "%WPPY%"
"%WPPY%" "%~dp0what_page.py"

rem ---- 프로그램 종료 ----
echo.
echo 프로그램이 종료되었습니다. (엔터를 누르면 창이 닫힙니다)
pause >nul

popd
exit /b 0
