@echo off
REM Run without building an exe (needs Python 3.11)
py -3.11 -m pip install -r requirements.txt
py -3.11 main.py
pause
