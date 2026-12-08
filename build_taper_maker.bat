@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Building TaperMaker
echo ============================================

python -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name TaperMaker ^
    --add-data "libs\thorlabs_apt\APT.dll;libs\thorlabs_apt" ^
    TaperMaker.py

if errorlevel 1 goto :error

echo.
echo Copying data files to dist...
copy /Y "Parameters*.txt" "dist\" >nul
copy /Y "Parametrs*.txt" "dist\" >nul
copy /Y "calibration.mjen" "dist\" >nul
copy /Y "zeroPower.txt" "dist\" >nul
if exist "saves" xcopy /E /I /Y "saves" "dist\saves" >nul

echo.
echo Build finished. Output: dist\TaperMaker.exe
goto :eof

:error
echo.
echo Build failed.
exit /b 1
