# Air Canvas: A Hand-Gesture Drawing Board

Draw, write and make 3D shapes in front of a webcam using only your hands.
Built with Python, OpenCV and the MediaPipe Hand Landmarker (a pre-trained model).

## Files
    main.py            the file you run: webcam, hand detection, window
    app.py             what each gesture does, drawing and menus
    gestures.py        turns the 21 hand points into poses (open, fist, peace, pinch...)
    shapes.py          shape recognition and the 3D shapes
    requirements.txt   libraries to install
    hand_landmarker.task   downloads by itself on the first run (internet needed)

## Setup on Windows (once)
1. Install Python 3.12 from python.org (tick "Add python.exe to PATH").
2. Open this folder in VS Code and open a terminal (Terminal > New Terminal).
3. Run, one line at a time:

        py -3.12 -m venv venv
        venv\Scripts\python -m pip install -r requirements.txt

## Run
    venv\Scripts\python main.py

Close other apps that use the camera. Press q (click the window first) to quit.

## Rules
- Both hands must be on screen. Left hand = mode, right hand = action.
- With one hand only, nothing is drawn or moved (thumbs up to edit text still works).
- Menu choices need a 1 to 3 second hold; a yellow ring shows progress.
- Keep the left hand open when you do not want anything to move.

## Gestures (Left | Right)
| Feature | Left | Right |
|---|---|---|
| Draw | Open palm | 1 finger |
| Stop drawing | Fist | 1 finger |
| Erase lines | Fist | Fist, move over lines |
| Remove 3D shape or text | Fist | Fist held on it about 2 sec |
| Change colour | Any | 1 finger on right colour bar, 1 sec |
| Move object | Fist | Peace sign on it |
| Enlarge / shrink | Fist | Peace sign, spread or close fingers |
| Move canvas | Peace sign | Peace sign, move both |
| 3D menu | Any | Open palm on drawing 3 sec, then 1 finger on a choice 3 sec |
| Rotate 3D | Open | Open palm on shape, move |
| Curve edges | Any | Drag 1 finger along top bar |
| Edit 3D again | Any | Palm held still on shape 3 sec |
| Stretch | Pinch | Pinch, move away or closer |
| Quick 3D | Open or fist | Pinch a closed 2D shape and pull |
| New text | Index finger | Index finger, making a T, 1 sec |
| Edit text | Any | Thumbs up on text, 1 sec |

Text: type on the keyboard, then press Enter.

3D options: original (your own outline), cube, cylinder, pyramid, cone, sphere, dome, cutaway.

## Keys (click the camera window first)
z remove newest object | c clear all | s save screenshot | h swap left/right | t new text box | q quit

## Problems
| Problem | Fix |
|---|---|
| Left and right swapped | Press h |
| Camera not found | Close Zoom/Meet, allow camera access, or set CAMERA = 1 in main.py |
| No module named mediapipe | Run with venv\Scripts\python, not the Run button |
| Model download fails | Open the MODEL_URL link from main.py in a browser and save the file here |
