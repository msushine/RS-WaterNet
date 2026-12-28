@echo off
setlocal
call "%~dp0scripts\launch.cmd" rswater.study %*
exit /b %errorlevel%
