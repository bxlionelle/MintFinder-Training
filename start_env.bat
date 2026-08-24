@echo off
REM =============================================================
REM   Auto-Activate Virtual Environment
REM   For: cat_whiskers | lemon_basil | mojito_mint Classifier
REM =============================================================

echo.
echo  ============================================================
echo    MintFinder Classifier
echo    cat_whiskers ^| lemon_basil ^| mojito_mint ^| unknown
echo  ============================================================
echo.

REM ── Check if venv exists ─────────────────────────────────────
IF NOT EXIST venv\Scripts\activate.bat (
    echo  [ERROR] Virtual environment not found!
    echo  Please run setup_env.bat first.
    echo.
    pause
    exit /b 1
)

REM ── Activate the environment ─────────────────────────────────
echo  [INFO] Activating virtual environment...
CALL venv\Scripts\activate.bat

echo  [OK] Environment is ready!
echo.
echo  ============================================================
echo    Quick Commands:
echo      python train_model.py
echo      python predict_webcam.py
echo      python predict.py path\to\image.jpg
echo      deactivate
echo  ============================================================
echo.

REM ── Stay in the terminal, ready to use ───────────────────────
cmd /k
