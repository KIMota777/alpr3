@echo off
setlocal
cd /d "%~dp0"
set "NET=%WINDIR%\Microsoft.NET\Framework64\v4.0.30319"
set "NAME=ALPR"
set "OPT="
if /I "%1"=="check" (
  set "NAME=ALPRTest"
  set "OPT=/define:CHECK"
)
"%NET%\csc.exe" /nologo /target:winexe /platform:x64 /win32icon:app.ico /optimize+ /codepage:65001 /out:..\%NAME%.exe %OPT% /reference:"%NET%\WPF\PresentationFramework.dll" /reference:"%NET%\WPF\PresentationCore.dll" /reference:"%NET%\WPF\WindowsBase.dll" /reference:System.Xaml.dll /reference:System.Web.Extensions.dll /resource:Window.xaml,Window.xaml Desktop.cs Metrics.cs
exit /b %errorlevel%

