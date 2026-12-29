@echo off
rem PART 9, STEP D - starts the bot in LIVE DEMO mode and restarts it if it exits.
rem
rem RUN IT YOURSELF, BY HAND (double-click, or type run_bot.bat in a terminal).
rem Orders go to the DEMO account only if DRY_RUN = False in bot.py. While DRY_RUN
rem is True this is a dry run: the bot checks every order and sends nothing.
rem
rem TO STOP THE BOT
rem   - New entries only: create a file named STOP in this folder. The bot then
rem     opens nothing new. A position it has open is still closed by the bot at
rem     its time exit. This window still starts (and restarts) the bot while the
rem     file exists, so that an open position gets its exit after a restart too.
rem   - Everything, exits included: close this window (or press Ctrl+C and
rem     answer Y), or switch the Algo Trading button off in the terminal.
rem Closing this window does NOT close an open position. A position keeps its
rem stop loss on the server. Look at the Trade tab of the terminal and close it
rem by hand if you want it closed.

cd /d "%~dp0"
call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo Could not activate the venv in %~dp0.venv
    pause
    exit /b 1
)

:loop
rem A STOP file does not keep the bot from starting: bot.py itself opens nothing
rem new while the file exists, and it must run to close a position of its own.
if exist STOP (
    echo %date% %time%  A file named STOP exists in this folder: the bot starts, but it opens nothing new.
    echo It only closes a position of its own at its time exit. Delete the file to allow new trades.
)
echo %date% %time%  Starting: python bot.py --live-demo
python bot.py --live-demo
echo.
echo %date% %time%  The bot exited with code %errorlevel%. It starts again in 30 seconds.
echo Close this window now if you do not want that.
timeout /t 30 /nobreak >nul
goto loop
