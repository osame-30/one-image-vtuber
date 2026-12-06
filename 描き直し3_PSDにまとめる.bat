@echo off
rem See-through のレイヤーと取り込んだパーツを、psd2live 用の model.psd にまとめる。取り込みのあとでダブルクリック。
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
%PY% -m redraw psd %*
pause
exit /b

:nopython
echo Python が見つかりません。
echo https://www.python.org/ から Python 3 を入れてから、もう一度ダブルクリックしてください。
echo 入れる画面で「Add python.exe to PATH」に印を付けてください。
pause
