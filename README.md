# ASL Alphabet Teacher

A local web app for practicing the American Sign Language (ASL) fingerspelling
alphabet. It uses your camera to recognize a hand pose, identify a letter, and
show feedback by comparing hand landmarks with reference poses.

## Run the app

### Requirements

- Python 3.12. If you don't have it, install it from
  [python.org](https://www.python.org/downloads/) first.
- A webcam, and a browser that can access it
- The model files:
  - `backend/models/asl_yolo.pt`
  - `backend/models/hand_landmarker.task`

The model files are required at those exact paths. They may not be included in
every copy of the project; if either is missing, obtain it from the project
maintainer before starting the server.

### Get the code

Either clone the repository with git:

```bash
git clone https://github.com/rpodugu21/ASL-Alphabet-Teacher.git
cd ASL-Alphabet-Teacher
```

or [download the ZIP](https://github.com/rpodugu21/ASL-Alphabet-Teacher/archive/refs/heads/main.zip),
unzip it, and open a terminal in the unzipped `ASL-Alphabet-Teacher-main`
folder.

Either way, you end up in the project folder. Then follow the steps for your
operating system below.

### Windows (PowerShell)

Open PowerShell in the project folder (the folder containing this README), then
run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
.\.venv\Scripts\python.exe backend\server.py
```

### Linux, macOS, or WSL

Open a terminal in the project folder, then run:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r backend/requirements.txt
.venv/bin/python backend/server.py
```

The first startup can take a little while as the machine-learning models load.
When the server is ready, open **http://localhost:5000** in your browser and
allow camera access. The Flask server serves the frontend as well as the API;
you do not need to install Node.js or start a separate frontend server.

To stop the server, press **Ctrl+C** in the terminal where it is running.

## Use the app

- **Live** mode analyzes the webcam continuously and displays recognition and
  pose feedback when available.
- Use the shutter button to save a photo. Open the thumbnail/photo viewer to
  review saved captures and their feedback.
- Captures and their analysis are stored locally under `backend/data/raw/`.

The classifier recognizes static poses for letters A–I and K–Y. J and Z require
movement and are not recognized as static poses.

## Troubleshooting

- **A model file is missing:** Confirm both required files are present in
  `backend/models/`. The server cannot initialize without them.
- **The browser cannot use the camera:** Open the app through
  `http://localhost:5000` and grant camera permission in the browser settings.
- **Port 5000 is already in use:** Stop the other service or choose another
  port. On macOS, for example, run `PORT=5001 .venv/bin/python backend/server.py`
  and open `http://localhost:5001`.
- **Installation fails:** Check that the virtual environment uses Python 3.12,
  then rerun the `pip install -r backend/requirements.txt` command for your
  operating system.

## Backend tests

The backend's feedback tests do not need the camera or model files. From the
project folder, run:

```bash
.venv/bin/python -m unittest discover -s backend -p 'test*.py'
```

On Windows PowerShell, use:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend -p "test*.py"
```

For details on feedback reports, sample generation, and normalization tools,
see [backend/README.md](backend/README.md).
