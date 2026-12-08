@echo off
setlocal
cd /d "%~dp0"

echo ============================================
echo  Building TaperMaker
echo ============================================

echo Regenerating ui\TM.py from ui\TM.ui...
python -m PyQt5.uic.pyuic "ui\TM.ui" -o "ui\TM.py"
if errorlevel 1 goto :error

python -m PyInstaller --noconfirm --clean --onefile --windowed ^
    --name TaperMaker ^
    --icon "assets\tapermaker.ico" ^
    --add-data "assets\tapermaker.ico;assets" ^
    --add-data "libs\thorlabs_apt\APT.dll;libs\thorlabs_apt" ^
    --collect-submodules instruments ^
    --hidden-import instruments.thorlabs.sc10 ^
    --hidden-import xdrlib ^
    --hidden-import xdrlib3 ^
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
