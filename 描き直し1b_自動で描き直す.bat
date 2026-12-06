@echo off
rem 自分の PC の Stable Diffusion WebUI（Forge など。--api で起動）で、下絵の塗る範囲を描き直す。PixAI の代わり。下絵のあとでダブルクリック。
cd /d "%~dp0"
set "PY=py -3"
where py >nul 2>nul
if errorlevel 1 set "PY=python"
%PY% -c "import sys" >nul 2>nul
if errorlevel 1 goto nopython
%PY% -c "import numpy, scipy, PIL; from psd_tools import PSDImage; PSDImage.create_pixel_layer_from_array" >nul 2>nul
if errorlevel 1 (
  echo 初回だけ、必要な部品を入れます。少し時間がかかります。
  %PY% -m pip install --user numpy scipy pillow "psd-tools>=1.26"
)
%PY% -m redraw auto --model animagine %*
pause
exit /b

:nopython
echo Python が見つかりません。
echo https://www.python.org/ から Python 3 を入れてから、もう一度ダブルクリックしてください。
echo 入れる画面で「Add python.exe to PATH」に印を付けてください。
pause
