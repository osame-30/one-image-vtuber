@echo off
rem 仕上げツール。psd2live でモデルを開き、設定の MCP を有効にしてからダブルクリック。
cd /d "%~dp0"
set "PY=py -3"
where py >nul 2>nul
if errorlevel 1 set "PY=python"
%PY% -c "import sys" >nul 2>nul
if errorlevel 1 goto nopython
%PY% -c "import numpy, scipy, PIL" >nul 2>nul
if errorlevel 1 (
  echo 初回だけ、必要な部品を入れます。少し時間がかかります。
  %PY% -m pip install --user numpy scipy pillow
)
%PY% -m finish %*
pause
exit /b

:nopython
echo Python が見つかりません。
echo https://www.python.org/ から Python 3 を入れてから、もう一度ダブルクリックしてください。
echo 入れる画面で「Add python.exe to PATH」に印を付けてください。
pause
