@echo off
echo Defining virtual environment...
if not exist venv (
    py -m venv venv
)
call venv\Scripts\activate.bat

echo Upgrading pip...
python -m pip install --upgrade pip

echo Installing required packages (Pillow, numpy, tensorflow)...
pip install Pillow numpy tensorflow

echo Starting Paddy Plant Disease Predictor...
python main.py
pause
