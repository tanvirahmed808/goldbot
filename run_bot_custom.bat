@echo off
rem Started by the dashboard's "Start bot" button. Same as run_bot.bat, but it passes the
rem options chosen on the dashboard to the bot, for example:
rem     run_bot_custom.bat --strategy sma_20_50_cross --sl-usd 8 --tp-r 2
rem
rem Orders go to the DEMO account only if DRY_RUN = False in bot.py.
rem Closing this window stops the bot. It does NOT close an open position: that keeps
rem its stop loss and take profit on the server.

cd /d "%~dp0"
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
echo %date% %time%  Starting: python bot.py --live-demo %*
python bot.py --live-demo %*
echo.
echo %date% %time%  The bot exited with code %errorlevel%. It starts again in 30 seconds.
echo Close this window now if you do not want that.
timeout /t 30 /nobreak >nul
goto loop
