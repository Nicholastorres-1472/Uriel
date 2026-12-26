# Uriel

Uriel finds moving objects in a video or a live camera feed, tracks them from frame to frame, and labels them as a ball, cat, drone, human or balloon.

## How it works

1. **Read:** a background thread reads frames. Video files keep every frame. A live camera keeps only the newest one, so the delay stays low.
2. **Detect:** OpenCV's MOG2 background subtraction learns what the background looks like and picks out what changes. Changes with an area of at least `MINAREA` get a box.
3. **Track:** a Kalman filter for each object predicts where it goes next, and each new box is matched to the most likely track. An object keeps its track through short gaps and bounces.
4. **Classify:** a second background thread compares a crop of each object with text descriptions, using OpenAI's CLIP model on [MLX](https://github.com/ml-explore/mlx). Objects that have moved go first.
5. **Draw:** a label appears once the classifier gives the same answer twice in a row with more than 40% confidence. Objects without a label are tracked but not drawn.

When it finishes, Uriel prints how fast it ran and where the time went.

## Setup

You need a Mac with Apple silicon and Python 3.12. The versions in `requirements.txt` are the ones Uriel is developed with.

**1. Get the code and install the packages**

```bash
git clone https://github.com/Nicholastorres-1472/Uriel.git
cd Uriel
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**2. Download the CLIP model (605 MB)**

The model is too large for this repository. It comes from [mlx-community/clip-vit-base-patch32](https://huggingface.co/mlx-community/clip-vit-base-patch32) on Hugging Face.

```bash
mkdir -p VisionModels/clip-vit-base-patch32
curl -fL -o VisionModels/clip-vit-base-patch32/weights.npz https://huggingface.co/mlx-community/clip-vit-base-patch32/resolve/main/weights.npz
```

**3. Add a video**

No test videos are included. Make a folder called `TestVideos`, put a video in it, and set `testVideo` in `settings.json` to its file name:

```json
"testVideo": "my-video.mp4",
```

To use a camera instead, set `CAMERA` to `true`. macOS asks for camera permission the first time.

**4. Run it**

```bash
python main.py
```

Press `q` in the video window to quit. By default Uriel stops by itself after 15 seconds.

Your folder should now look like this:

```
Uriel/
├── main.py
├── settings.json
├── TestVideos/
│   └── my-video.mp4
└── VisionModels/
    └── clip-vit-base-patch32/
        └── weights.npz
```

## Settings

Edit `settings.json` to change these. `settings.json.example` has every setting, so you can copy from it. JSON files can't have comments.

| Setting | What it does |
|---|---|
| `CAMERA` | `true` uses a camera, `false` uses `testVideo` |
| `CAMERA_SOURCE` | Which camera to use, `0` is the first one |
| `testVideo` | File name of a video in `TestVideos` |
| `SHOWVIDEO` | Shows the video window |
| `RECORDING` | Saves the result, with boxes and labels, to `auto_output.mp4` |
| `TIMESTOP` | Stops after `TIMEDURATION` seconds |
| `TIMEDURATION` | How many seconds to run when `TIMESTOP` is on |
| `MINAREA` | Smallest change, in pixels, that counts as an object. Raise it if noise gets boxes |
| `DEBUG` | Slows the video down |
| `detectorSettings` | MOG2 options: `history` (frames used to learn the background), `varThreshhold` (higher is less sensitive) and `shadow` (detect shadows) |

These are optional. Add them to `settings.json` to change the default:

| Setting | Default | What it does |
|---|---|---|
| `LABELCONFIDENCE` | `40` | Confidence, in percent, that an answer must exceed to count |
| `LABELCONFIRMATIONS` | `2` | How many matching answers in a row a label needs |
| `ONLYIDENTIFIED` | `true` | `false` also draws some objects without a label, showing only their size |
| `CLASSIFIER` | `"clip"` | `"resnet50"` uses the older model described below |

## Recognizing other objects

The objects are described in words in `makeClipLabels.py`, so adding one needs no training. The script also needs CLIP's two vocabulary files:

```bash
cd VisionModels/clip-vit-base-patch32
curl -fLO https://huggingface.co/mlx-community/clip-vit-base-patch32/resolve/main/vocab.json
curl -fLO https://huggingface.co/mlx-community/clip-vit-base-patch32/resolve/main/merges.txt
cd ../..
```

Add a line to `OBJECTS` in `makeClipLabels.py`, then run it to update `clipLabels.npz`:

```bash
python makeClipLabels.py
```

## Using ResNet50 instead

ResNet50 knows the 1,000 ImageNet categories in `labels.txt`. Install its package, download the [model](https://huggingface.co/mlx-vision/resnet50-mlxim) (102 MB), and set `CLASSIFIER` to `"resnet50"`:

```bash
pip install mlx-image==0.1.10
mkdir -p VisionModels
curl -fL -o VisionModels/resnet50.safetensors https://huggingface.co/mlx-vision/resnet50-mlxim/resolve/main/model.safetensors
```

## Limitations

- Uriel only sees movement. Something that stays still fades into the background, and a person who is mostly still may get small boxes around the parts that move.
- Small or blurry objects can get the wrong label, or none.

## If something goes wrong

| Message | Fix |
|---|---|
| `Can't find the video` | Check that `testVideo` matches a file in `TestVideos` |
| `Camera could not open` | Check that the camera is connected, and allowed in macOS privacy settings |
| `Can't find the model` | Download the model to the path in the message |
| `No such file or directory: 'settings.json'` | Run Uriel from the `Uriel` folder |
| `JSONDecodeError` | `settings.json` has a comment, a missing comma or an extra comma |

## Files

| File | What it does |
|---|---|
| `main.py` | Runs everything, draws the boxes and prints the timings |
| `videoReader.py` | Reads the video or camera in the background |
| `detector.py` | Finds movement with MOG2 |
| `trackers.py` | Tracks objects and decides which labels to show |
| `classifier.py` | Loads CLIP or ResNet50 and runs it in the background |
| `clipModel.py` | The CLIP model in MLX |
| `requirements.txt` | The packages Uriel needs |
| `makeClipLabels.py` | Makes `clipLabels.npz`, the descriptions CLIP compares with |
