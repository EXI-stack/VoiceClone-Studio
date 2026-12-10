@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo === VoiceClone Studio ===

:: 1. uv is installed from Astral's official PowerShell installer if absent.
where uv >nul 2>nul
if errorlevel 1 (
    if exist "%USERPROFILE%\.local\bin\uv.exe" (
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    ) else (
        echo [1/4] Установка uv с https://astral.sh/uv/install.ps1 ...
        powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        if errorlevel 1 (
            echo [Ошибка] Не удалось выполнить установщик uv.
            pause
            exit /b 1
        )
        set "PATH=%USERPROFILE%\.local\bin;%PATH%"
    )
)

where uv >nul 2>nul
if errorlevel 1 (
    echo [Ошибка] uv не найден. Проверьте PATH или установите его вручную: https://docs.astral.sh/uv/
    pause
    exit /b 1
)

:: 2. Create isolated Python 3.11 environment.
if not exist ".venv\.installed" (
    if not exist ".venv\Scripts\python.exe" (
        echo [2/4] Создание .venv с Python 3.11. При необходимости uv скачает Python.
        uv venv .venv --python 3.11
        if errorlevel 1 (
            echo [Ошибка] Не удалось создать окружение Python 3.11.
            pause
            exit /b 1
        )
    )

    if not exist "uv.lock" (
        echo [Внимание] uv.lock ещё не создан. Сейчас uv разрешит зависимости из pyproject.toml.
        echo После этого созданный uv.lock можно сохранить в репозиторий для воспроизводимых установок.
        uv lock
        if errorlevel 1 (
            echo [Ошибка] Не удалось создать uv.lock. Проверьте интернет и pyproject.toml.
            pause
            exit /b 1
        )
    )

    :: 3. Install PyTorch first from the correct upstream index.
    nvidia-smi >nul 2>nul
    if not errorlevel 1 (
        echo [3/4] NVIDIA GPU найдена. Установка PyTorch 2.6.0 CUDA 12.4...
        uv pip install --python .venv\Scripts\python.exe torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
        if errorlevel 1 (
            echo [Ошибка] Не удалось установить CUDA-сборку PyTorch.
            pause
            exit /b 1
        )
        .venv\Scripts\python.exe -c "import torch,sys; print('PyTorch',torch.__version__,'CUDA',torch.version.cuda); sys.exit(0 if torch.version.cuda else 2)"
        if errorlevel 1 (
            echo [Ошибка] В CUDA-сценарии установлена сборка PyTorch без CUDA. Установка остановлена.
            pause
            exit /b 1
        )
    ) else (
        echo [3/4] NVIDIA GPU не обнаружена. Установка PyTorch CPU...
        uv pip install --python .venv\Scripts\python.exe torch==2.6.0 torchaudio==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
        if errorlevel 1 (
            echo [Ошибка] Не удалось установить CPU-сборку PyTorch.
            pause
            exit /b 1
        )
    )

    :: 4. Export the committed lock and install its full package set without a
    :: dependency resolver pass. This prevents PyPI from replacing the PyTorch
    :: build just installed from the CUDA/CPU index above.
    echo [4/4] Экспорт uv.lock и установка зафиксированных зависимостей...
    uv export --locked --format requirements-txt --no-emit-project --no-emit-package torch --no-emit-package torchaudio --no-emit-package torchvision --output-file requirements.lock.txt
    if errorlevel 1 (
        echo [Ошибка] Не удалось экспортировать uv.lock. Проверьте pyproject.toml / uv.lock.
        pause
        exit /b 1
    )
    uv pip install --python .venv\Scripts\python.exe --no-deps -r requirements.lock.txt
    if errorlevel 1 (
        echo [Ошибка] Установка зафиксированных зависимостей завершилась с ошибкой.
        pause
        exit /b 1
    )

    :: Final guard: refuse to mark the environment installed if PyTorch was altered.
    .venv\Scripts\python.exe -c "import torch,sys; print('PyTorch',torch.__version__,'CUDA',torch.version.cuda); sys.exit(0 if torch.__version__.split('+')[0]=='2.6.0' else 3)"
    if errorlevel 1 (
        echo [Ошибка] После установки пакетов версия PyTorch отличается от закреплённой 2.6.0.
        pause
        exit /b 1
    )
    nvidia-smi >nul 2>nul
    if not errorlevel 1 (
        .venv\Scripts\python.exe -c "import torch,sys; sys.exit(0 if torch.version.cuda else 4)"
        if errorlevel 1 (
            echo [Ошибка] Проверка CUDA не пройдена после установки зависимостей.
            pause
            exit /b 1
        )
    )
    echo ok > ".venv\.installed"
)

echo Запуск VoiceClone Studio...
.venv\Scripts\python.exe main.py
if %errorlevel% neq 0 pause
