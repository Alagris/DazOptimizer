@echo off
setlocal EnableExtensions

REM Build a clean Blender add-on ZIP from this add-on directory.
REM Output: ..\DazOptim.zip

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%") do set "SOURCE_DIR=%%~fI"
for %%I in ("%SCRIPT_DIR%\..") do set "OUTPUT_DIR=%%~fI"
set "ZIP_NAME=DazOptim.zip"
set "ZIP_PATH=%OUTPUT_DIR%\%ZIP_NAME%"
set "STAGING_PARENT=%TEMP%\DazOptim-build-%RANDOM%"
set "STAGING_DIR=%STAGING_PARENT%\DazOptim"

echo Building %ZIP_PATH%

if exist "%STAGING_PARENT%" rmdir /s /q "%STAGING_PARENT%"
if exist "%ZIP_PATH%" del /q "%ZIP_PATH%"
mkdir "%STAGING_DIR%"

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$source = $env:SOURCE_DIR; $dest = $env:STAGING_DIR; " ^
    "$excludeDirs = @('.git', '.idea', '.vscode', '__pycache__', 'devtools'); " ^
    "$excludeFiles = @('.gitignore', '*.pyc', 'before.json', 'after.json', 'unified.json', 'build_zip.bat', '*.zip', 'Thumbs.db', 'desktop.ini'); " ^
    "Get-ChildItem -LiteralPath $source -Force | Where-Object { " ^
    "    $excludedDir = $_.PSIsContainer -and $excludeDirs -contains $_.Name; " ^
    "    $name = $_.Name; " ^
    "    $excludedFile = -not $_.PSIsContainer -and [bool]($excludeFiles | Where-Object { $name -like $_ }); " ^
    "    -not $excludedDir -and -not $excludedFile " ^
    "} | ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $dest -Recurse -Force }; " ^
    "Get-ChildItem -LiteralPath $dest -Force -Recurse -Directory | Where-Object { $excludeDirs -contains $_.Name } | Remove-Item -Recurse -Force; " ^
    "Get-ChildItem -LiteralPath $dest -Force -Recurse -File | Where-Object { " ^
    "    $name = $_.Name; [bool]($excludeFiles | Where-Object { $name -like $_ }) " ^
    "} | Remove-Item -Force"

if errorlevel 1 (
    echo Failed to stage add-on files.
    rmdir /s /q "%STAGING_PARENT%"
    exit /b 1
)

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
    "$parent = $env:STAGING_PARENT; $zip = $env:ZIP_PATH; " ^
    "Compress-Archive -LiteralPath (Join-Path $parent 'DazOptim') -DestinationPath $zip -CompressionLevel Optimal"

if errorlevel 1 (
    echo Failed to create ZIP.
    rmdir /s /q "%STAGING_PARENT%"
    exit /b 1
)

rmdir /s /q "%STAGING_PARENT%"

echo.
echo Created: %ZIP_PATH%
exit /b 0
