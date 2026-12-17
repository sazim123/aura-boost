@echo off
REM Local build (needs Python 3.11 from python.org)
py -3.11 -m venv venv
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt pyinstaller
pyinstaller --noconfirm --windowed --name AuraCam --collect-all mediapipe --collect-all pyvirtualcam --collect-all imageio_ffmpeg --hidden-import tracker --hidden-import PIL.ImageTk main.py
echo.
echo Done: dist\AuraCam\AuraCam.exe
pause
