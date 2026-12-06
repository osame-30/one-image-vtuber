@echo off
rem iPhone (VTube Studio app) -> browser Live2D. Close this window to stop.
cd /d "%~dp0"
python server.py --open
pause
