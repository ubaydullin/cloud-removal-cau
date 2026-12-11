@echo off
REM === LOCAL TRAINING LAUNCHER (Attention U-Net, 150 epochs, CPU) ===
cd /d "%~dp0"
backend\.venv\Scripts\python.exe local_train.py
pause
