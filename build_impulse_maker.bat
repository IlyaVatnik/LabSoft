@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Building ImpulseMaker
echo ============================================

echo Regenerating ui\IM.py from ui\IM.ui...
python -m PyQt5.uic.pyuic "ui\IM.ui" -o "ui\IM.py"
if errorlevel 1 goto :error

python -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name ImpulseMaker ^
    --icon "assets\impulsemaker.ico" ^
    --add-data "assets\impulsemaker.ico;assets" ^
    --add-data "libs\thorlabs_apt\APT.dll;libs\thorlabs_apt" ^
    --collect-submodules instruments ^
    --hidden-import instruments.thorlabs.sc10 ^
    --hidden-import xdrlib ^
    --hidden-import xdrlib3 ^
    ImpulseMaker.py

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
