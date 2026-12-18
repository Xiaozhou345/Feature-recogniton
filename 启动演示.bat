@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动三模型演示界面...
"C:\Python313\python.exe" demo_gui.py
if errorlevel 1 (
    echo.
    echo 启动失败，请把上面的报错信息发给同学F
    pause
)
