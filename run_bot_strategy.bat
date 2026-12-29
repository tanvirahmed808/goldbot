@echo off
rem Like run_bot.bat, but the direction of a new trade comes from a chart pattern:
rem     run_bot_strategy.bat fibonacci_61.8
rem Names: fibonacci_38.2 fibonacci_50.0 fibonacci_61.8 engulfing_with_trend pin_bar_with_trend
rem        donchian_20_breakout sma_20_50_cross rsi_30_70_reversal trend_pullback_sma
rem No pattern passed the back-test: none has a proven edge. DEMO account only.
rem Orders are sent only if DRY_RUN = False in bot.py. Run ONE bot window only.
rem To stop: see the notes at the top of run_bot.bat (STOP file = no new entries; closing
rem this window = everything, and an open position is then NOT closed).

cd /d "%~dp0"
if "%~1"=="" (
    echo Give the name of a pattern, for example: run_bot_strategy.bat fibonacci_61.8
    pause
    exit /b 1
)
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo Could not activate the venv in %~dp0.venv
    pause
    exit /b 1
)

:loop
if exist STOP (
    echo %date% %time%  A file named STOP exists in this folder: the bot starts, but it opens nothing new.
)
echo %date% %time%  Starting: python bot.py --live-demo --strategy %~1
python bot.py --live-demo --strategy %~1
echo.
echo %date% %time%  The bot exited with code %errorlevel%. It starts again in 30 seconds.
echo Close this window now if you do not want that.
timeout /t 30 /nobreak >nul
goto loop
