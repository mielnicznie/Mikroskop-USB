@echo off
cd /d "%~dp0"
python -c "import cv2, PySide6, pygrabber, imageio_ffmpeg" 2>nul || (
  echo Instaluje brakujace biblioteki...
  python -m pip install -r requirements.txt || (pause & exit /b 1)
)
start "" pythonw "%~dp0Mikroskop.pyw"
