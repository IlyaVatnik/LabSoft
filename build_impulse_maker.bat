@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Building ImpulseMaker
echo ============================================

set "PYTHON=python"
if exist ".venv-build\Scripts\python.exe" set "PYTHON=.venv-build\Scripts\python.exe"

echo Regenerating ui\IM.py from ui\IM.ui...
%PYTHON% -m PyQt5.uic.pyuic "ui\IM.ui" -o "ui\IM.py"
if errorlevel 1 goto :error

%PYTHON% -m PyInstaller --noconfirm --clean ImpulseMaker.spec

if errorlevel 1 goto :error

echo.
echo Copying data files to dist...
copy /Y "Parameters*.txt" "dist\" >nul
copy /Y "Parametrs*.txt" "dist\" >nul
copy /Y "calibration.mjen" "dist\" >nul
copy /Y "zeroPower.txt" "dist\" >nul
if exist "saves" xcopy /E /I /Y "saves" "dist\saves" >nul

echo.
echo Build finished. Output: dist\ImpulseMaker.exe
goto :eof

:error
echo.
echo Build failed.
exit /b 1
