@echo off
echo ===================================================
echo   CardioCare AI - 1-Click Git & GitHub Push Helper
echo ===================================================
echo.
echo Initializing Git repository...
git init
git add .
git commit -m "Initial commit: CardioCare AI Clinical & CAD Prediction Platform"
echo.
echo ---------------------------------------------------
echo Now, create a new repository on https://github.com
echo Then paste your GitHub repository URL below:
echo ---------------------------------------------------
set /p REPO_URL="Enter GitHub Repo URL (e.g. https://github.com/username/repo.git): "
git branch -M main
git remote add origin %REPO_URL%
git push -u origin main
echo.
echo ===================================================
echo   Successfully pushed to GitHub!
echo   You can now connect this repo on Render.com or
echo   Streamlit Cloud for instant 1-click deployment!
echo ===================================================
pause
