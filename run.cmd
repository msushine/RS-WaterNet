@echo off
setlocal
call "%~dp0scripts\launch.cmd" rswater %*
exit /b %errorlevel%
