@echo off
setlocal
call "%~dp0scripts\launch.cmd" ui.app %*
exit /b %errorlevel%
