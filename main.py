import atexit
import os
import sys
import time
import cv2
import json


from trackers import Tracker, measurementFromBox
from detector import MotionDetector
from classifier import ClassifierWorker, loadClassifier
from videoReader import VideoReader

with open('settings.json', 'r') as file:
    settings=json.load(file)

DEBUG = settings["DEBUG"]
CAMERA = settings["CAMERA"]
RECORDING = settings["RECORDING"]
TIMESTOP = settings["TIMESTOP"]
SHOWVIDEO = settings["SHOWVIDEO"]
TIMEDURATION = settings["TIMEDURATION"]
MINAREA = settings["MINAREA"]
LABELCONFIDENCE = settings.get("LABELCONFIDENCE", 40)
ONLYIDENTIFIED = settings.get("ONLYIDENTIFIED", True)
# Boxes of unidentified objects are only drawn above this confidence (percent)
BOXCONFIDENCE = 15
# This many answers in a row must agree before a label is shown
LABELCONFIRMATIONS = settings.get("LABELCONFIRMATIONS", 2)
CLASSIFIER = settings.get("CLASSIFIER", "clip")
testVideo = settings["testVideo"]
    
# Variable for test video 
if CAMERA: source = settings["CAMERA_SOURCE"]
else:
    source = f"./TestVideos/{testVideo}"
    if not os.path.isfile(source):
        sys.exit(f"Can't find the video {source}. Put it there, or change testVideo in settings.json")

# Loads the classifier and the names it can give
classify, categories = loadClassifier(CLASSIFIER)
print(f"Loaded the {CLASSIFIER} classifier with {len(categories)} labels.")

# Writes text under a box, or above it when there is no room, and always inside the picture
def drawText(frame, text, box):
    x, y, w, h = box
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    # The text grows with the video, and shrinks if it is wider than the picture
    scale = max(0.5, min(height, width) / 1080)
    thickness = max(1, round(2 * scale))
    outline = thickness + 2 * max(1, round(1.5 * scale))
    (textWidth, textHeight), below = cv2.getTextSize(text, font, scale, outline)
    if textWidth + 2 * outline > width:
        scale *= width / (textWidth + 2 * outline)
        (textWidth, textHeight), below = cv2.getTextSize(text, font, scale, outline)

    # Space the text needs above and below its baseline, the | is a bit taller than textHeight
    above, below = textHeight + outline + round(6 * scale), below + outline
    baseline = y + h + above
    if baseline + below > height:
        baseline = y - below
    baseline = min(max(baseline, above), height - below)
    left = max(outline, min(x, width - textWidth - outline))
    # Green on a black outline can be read on light and dark backgrounds
    cv2.putText(frame, text, (left, baseline), font, scale, (0, 0, 0), outline, cv2.LINE_AA)
    cv2.putText(frame, text, (left, baseline), font, scale, (0, 255, 0), thickness, cv2.LINE_AA)


# Opens Camera/Video and times it
openTime = time.time()
cam = cv2.VideoCapture(source)
endOpenTime = time.time()
totalOpenTime = endOpenTime - openTime

# Camera settings for recording
if RECORDING:
    width = int(cam.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cam.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cam.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('auto_output.mp4', fourcc, fps, (width, height))

# Initializes imshow Timer
imshowTime = 0

# Error handling if camera fails to open
if not cam.isOpened():
    sys.exit("Camera could not open" if CAMERA else f"Could not open the video {source}")

# Starts the classifier thread before the timer, so its warm up isn't counted
classifierWorker = ClassifierWorker(classify)
atexit.register(classifierWorker.stop)

# Initializes performance measuring variables
total_frames = 0
startTime = time.time()
decode_time = 0.0
math_time = 0.0
draw_time = 0.0
recordingTime = 0.0
TrackerTime = 0.0

totalBoxes = 0

# Initializes the motionDetector class from detector.py
detector = MotionDetector(history=settings["detectorSettings"]["history"], varThreshhold=settings["detectorSettings"]["varThreshhold"], shadow=settings["detectorSettings"]["shadow"])
Tracker = Tracker(classifierWorker, LABELCONFIDENCE, LABELCONFIRMATIONS)

# Reads the video in the background, atexit stops the threads even if the program crashes
videoReader = VideoReader(cam, live=CAMERA)
atexit.register(videoReader.stop)
while True:
    frame = 0
    # Reads camera input | times it for performance measuring.
    t0 = time.time()
    ret, video, videoTime = videoReader.read()
    if not ret:
        print("Error: Can't receive frame (stream end?). Exiting...")
        break
    t1 = time.time()
    decode_time += (t1 - t0)

    # Uses the getBoundingBoxes function from detector.py | times it for performance measuring
    t2 = time.time()
    boxes = detector.getBoundingBoxes(frame=video, minArea=MINAREA)
    t3 = time.time()
    math_time += (t3-t2)


    # Matches the boxes to tracks and picks up finished labels
    tTrackerTimeStart = time.time()
    tracks = Tracker.update(videoTime, [measurementFromBox(box) for box in boxes])
    Tracker.applyResults(categories)
    Tracker.requestLabels(tracks, video)
    totalBoxes += len(boxes)
    tTrackerTimeEnd = time.time()
    TrackerTime += tTrackerTimeEnd - tTrackerTimeStart

    # Draws the bounding boxes on the raw video input, after all crops are taken so they stay clean
    t4 = time.time()
    for (x, y, w, h), track in zip(boxes, tracks):
        identified = track.shownLabel is not None
        # Tracks have no confidence until they are classified
        if identified or (not ONLYIDENTIFIED and track.confidence is not None and track.confidence > BOXCONFIDENCE):
            cv2.rectangle(video, (x,y), (x + w, y + h), (0, 255, 0), 2)
            text = f"size {w*h}"
            if identified:
                text = f"{track.shownLabel} {track.shownConfidence:.0f}% | {text}"
            drawText(video, text, (x, y, w, h))
    t5= time.time()
    draw_time += (t5 - t4)

    # Displays the video feeds | Timed for performance measuring
    t6 = time.time()
    if SHOWVIDEO:
        cv2.imshow('video feed', video)

    # allows the program to be exited without "crashing" also allows imShow window to appear | reduces performance
    if SHOWVIDEO:
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    t7 = time.time()
    imshowTime += (t7 - t6)

    # Measures total frames processed 
    total_frames += 1
    frame += 1

    # Slows down video for debug purposes
    if DEBUG: time.sleep(0.05)

    if TIMESTOP: 
        if ((time.time() - startTime) > TIMEDURATION):
            break

    t8 = time.time()
    # if recording
    if RECORDING:
        out.write(video)
    t9 = time.time()
    recordingTime += (t9 - t8)


# Calculates performance
endTime = time.time()
totalTime = endTime - startTime
averageFPS = total_frames / totalTime
MlxPrepTime = Tracker.prepTime
TrackerTime = TrackerTime - MlxPrepTime
averageLabelDelay = Tracker.labelDelayTotal / max(1, Tracker.labelsApplied)

# Stops the background threads
videoReader.stop()
classifierWorker.stop()

print(f"Total Frames: {total_frames}")
print(f"Total time: {totalTime:.2f}")
print(f"FPS: {averageFPS:.2f}")
print(f"Total Opening Time: {totalOpenTime:.2f} seconds")
print(f"Total Time Waiting For Frames: {decode_time:.2f} seconds")
print(f"Total Math Time: {math_time:.2f} seconds")
print(f"Total Draw Time: {(draw_time):.2f} seconds")
print(f"Total imshow Time: {imshowTime:.2f} seconds")
print(f"Total Recording Time: {recordingTime:.2f} seconds")
print(f"Total MlxPrep Time: {MlxPrepTime:.2f} seconds")
print(f"Total Tracker Time: {TrackerTime:.2f} seconds")
print(f"Total Bounding Boxes: {totalBoxes}")
print(f"Total Tracks: {Tracker.totalTracks()}")
print("Background threads (run alongside the main loop):")
print(f"Total Decode Time (cap.read): {videoReader.decodeTime:.2f} seconds")
print(f"Total Classify Time: {classifierWorker.classifyTime:.2f} seconds")
print(f"Classifications: {classifierWorker.completed}, put off because the classifier was busy: {Tracker.skipped}")
print(f"Classifier delay in frames: average {averageLabelDelay:.1f}, longest {Tracker.labelDelayMax}")
print(f"Camera frames skipped: {videoReader.droppedFrames}")

cam.release()
cv2.destroyAllWindows()