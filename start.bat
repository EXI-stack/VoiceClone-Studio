@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo === VoiceClone Studio ===

:: 1. Проверка и автоустановка пакетного менеджера uv
where uv >nul 2>nul
if %errorlevel% neq 0 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo [1/3] Установка uv...
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    )
)

where uv >nul 2>nul
if %errorlevel% neq 0 (
    echo [Ошибка] Не удалось установить uv. Проверьте интернет и повторите запуск.
    pause
    exit /b 1
)

:: 2. Первичная установка окружения и зависимостей
if not exist ".venv\.installed" (
    if not exist ".venv\Scripts\python.exe" (
        echo [2/3] Создание изолированного окружения Python 3.11...
        uv venv .venv --python 3.11
        if %errorlevel% neq 0 (
            echo [Ошибка] Не удалось скачать Python 3.11.
            pause
            exit /b 1
        )
    )

    :: Автоопределение видеокарты NVIDIA
    nvidia-smi >nul 2>nul
    if %errorlevel% equ 0 (
        echo [2/3] Найдена NVIDIA GPU. Установка PyTorch CUDA 12.4...
        uv pip install --python .venv\Scripts\python.exe torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cu124
    ) else (
        echo [2/3] NVIDIA GPU не найдена. Установка PyTorch CPU...
        uv pip install --python .venv\Scripts\python.exe torch torchaudio torchvision --index-url https://download.pytorch.org/whl/cpu
    )
    if %errorlevel% neq 0 (
        echo [Ошибка] Сбой при установке PyTorch.
        pause
        exit /b 1
    )

    echo [3/3] Установка библиотек проекта...
    uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    if %errorlevel% neq 0 (
        echo [Ошибка] Сбой при установке зависимостей из requirements.txt.
        pause
        exit /b 1
    )

    echo ok > ".venv\.installed"
)

:: 3. Запуск студии
echo Запуск VoiceClone Studio...
.venv\Scripts\python.exe main.py
if %errorlevel% neq 0 pause