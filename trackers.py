from dataclasses import dataclass
import math
from time import perf_counter
import cv2
import numpy as np

# How far a track may jump: SIGMAS standard deviations plus part of the object's size, but never more than MAXDIST + size
SIGMAS = 3
SIZESHARE = 0.35
MAXDIST = 90
# Boxes whose size differs more than this many times from the track's are not the same object
MAXSIZERATIO = 3
# How quickly objects can change speed, and how fast a new object may be moving (pixels and seconds)
ACCELERATION = 4000
NEWTRACKSPEED = 600
# Tracks that go unmatched for longer than this many seconds are deleted
MAXMISSINGTIME = 2.0
# A lost track that was clearly moving keeps moving for this many seconds, so it can be picked up again after a gap.
# Other lost tracks stay where they were, otherwise flickering boxes would take over each other's tracks
COASTTIME = 0.3
# Clearly moving means seen in this many frames in a row, with prediction errors below this share of the distance moved
MOVINGSIGHTINGS = 5
MOVINGERROR = 0.3
# An object counts as moved once it is this many times its own size away from where it was first seen
MOVEDSIZES = 0.5
# A track must be seen in this many frames before it is classified, so short flickers are skipped
MINFRAMESTOCLASSIFY = 3
# After that it is classified again every this many updates
CLASSIFYINTERVAL = 10
# A label that still has to be confirmed is checked again after this many updates
CONFIRMINTERVAL = 2


# One position reading. Any sensor that can give a position in pixels and an uncertainty can make one
@dataclass
class Measurement:
    x: float
    y: float
    sigma: float
    # Optional, only known for boxes
    box: tuple[int, int, int, int] | None = None


def measurementFromBox(box):
    (x, y, w, h) = box
    return Measurement(x + w / 2, y + h / 2, 2 + 0.05 * math.sqrt(w * h), box)


# Constant velocity Kalman filter for a position. x and y have the same uncertainty, so they share one covariance
class KalmanFilter:
    def __init__(self, time, x, y, sigma):
        self.time = time
        self.x, self.y = x, y
        self.vx, self.vy = 0.0, 0.0
        self.pPos, self.pCross, self.pVel = sigma ** 2, 0.0, NEWTRACKSPEED ** 2
        self.sightingsInARow = 1
        # Averages of the distance moved and the prediction error per frame
        self.moved = 0.0
        self.error = 0.0

    def isMoving(self):
        return self.sightingsInARow >= MOVINGSIGHTINGS and self.error < MOVINGERROR * self.moved

    # How many seconds of movement to predict, interval is the time since the previous frame
    def moveTime(self, time, interval):
        return max(0.0, min(time - self.time, max(interval, COASTTIME if self.isMoving() else 0.0)))

    # Position and position variance at a later time, doesn't change the filter
    def predict(self, time, interval):
        move = self.moveTime(time, interval)
        variance = self.pPos + 2 * move * self.pCross + move ** 2 * self.pVel + (ACCELERATION * move ** 2 / 2) ** 2
        return self.x + self.vx * move, self.y + self.vy * move, variance

    # Forgets the velocity but keeps the position, for objects that suddenly change direction, like a bouncing ball
    def restart(self):
        speed2 = self.vx ** 2 + self.vy ** 2
        self.vx, self.vy = 0.0, 0.0
        self.pCross, self.pVel = 0.0, max(NEWTRACKSPEED ** 2, speed2)

    def update(self, time, interval, x, y, sigma):
        predictedX, predictedY, pPos = self.predict(time, interval)
        move = self.moveTime(time, interval)
        pCross = self.pCross + move * self.pVel + ACCELERATION ** 2 * move ** 3 / 2
        pVel = self.pVel + (ACCELERATION * move) ** 2
        gainPos = pPos / (pPos + sigma ** 2)
        gainVel = pCross / (pPos + sigma ** 2)
        errorX, errorY = x - predictedX, y - predictedY
        self.x, self.y = predictedX + gainPos * errorX, predictedY + gainPos * errorY
        self.vx, self.vy = self.vx + gainVel * errorX, self.vy + gainVel * errorY
        self.pPos, self.pCross, self.pVel = (1 - gainPos) * pPos, (1 - gainPos) * pCross, pVel - gainVel * pCross
        # The prediction error says little until the speed is known, so it counts from the third sighting
        if time - self.time > 1.5 * interval:
            self.sightingsInARow = 0
        self.sightingsInARow += 1
        if self.sightingsInARow > 2:
            self.moved += 0.3 * (math.hypot(self.vx, self.vy) * move - self.moved)
            self.error += 0.3 * (math.hypot(errorX, errorY) - self.error)
        self.time = time


class Tracker:
    # An object is identified once this many answers in a row give the same label, all above minConfidence (percent)
    def __init__(self, worker, minConfidence=40, confirmations=2):
        self.worker = worker
        self.minConfidence = minConfidence
        self.confirmations = confirmations
        self.next_track_id = 0
        self.tracks = []
        self.frameCount = 0
        self.lastTime = None
        self.skipped = 0
        self.labelsApplied = 0
        self.labelDelayTotal = 0
        self.labelDelayMax = 0
        self.prepTime = 0.0

    # Takes all measurements made at one time (in seconds) and returns the track of each one, in the same order
    def update(self, time, measurements):
        self.frameCount += 1
        interval = 0.0 if self.lastTime is None else time - self.lastTime
        self.lastTime = time
        self.tracks = [track for track in self.tracks if time - track.filter.time <= MAXMISSINGTIME]
        matches = self.matchTracks(time, interval, measurements)
        result = []
        for i, measurement in enumerate(measurements):
            track, bounced = matches.get(i, (None, False))
            if track is None:
                track = self.createTrack(time, measurement)
            else:
                if bounced:
                    track.filter.restart()
                track.filter.update(time, interval, measurement.x, measurement.y, measurement.sigma)
            if measurement.box is not None:
                track.box = measurement.box
            track.frames_seen += 1
            result.append(track)
        return result

    # Pairs measurements with predicted track positions, the most likely pairs go first.
    # Returns the track of each matched measurement, and whether it bounced
    def matchTracks(self, time, interval, measurements):
        if not self.tracks or not measurements:
            return {}
        predicted = np.array([track.filter.predict(time, interval) for track in self.tracks])
        measured = np.array([(m.x, m.y, m.sigma ** 2) for m in measurements])
        trackSize = np.array([track.box[2:] if track.box else (0, 0) for track in self.tracks], dtype=float)
        size = np.array([m.box[2:] if m.box else (0, 0) for m in measurements], dtype=float)

        # An object that bounces is far from its prediction but still close to where it just was
        last = np.array([(track.filter.x, track.filter.y) for track in self.tracks])
        seenLastFrame = np.array([time - track.filter.time <= 1.5 * interval for track in self.tracks])
        distance2 = (measured[:, None, 0] - predicted[None, :, 0]) ** 2 + (measured[:, None, 1] - predicted[None, :, 1]) ** 2
        variance = measured[:, None, 2] + predicted[None, :, 2]
        objectSize = np.sqrt(np.minimum(size.prod(axis=1)[:, None], trackSize.prod(axis=1)[None, :]))
        limit = np.minimum(SIGMAS * np.sqrt(variance), MAXDIST) + SIZESHARE * objectSize
        cost = distance2 / variance + 2 * np.log(variance)
        lastDistance2 = (measured[:, None, 0] - last[None, :, 0]) ** 2 + (measured[:, None, 1] - last[None, :, 1]) ** 2
        nearLast = (lastDistance2 <= limit ** 2) & seenLastFrame[None, :]
        allowed = (distance2 <= limit ** 2) | nearLast
        # The velocity is wrong if the object is this far off, so it is worked out again
        bounced = (distance2 > SIGMAS ** 2 * variance) & seenLastFrame[None, :]

        # Sizes are only compared when both sides have one
        known = (size[:, None, 0] > 0) & (trackSize[None, :, 0] > 0)
        change = np.abs(np.log(np.maximum(size[:, None, :], 1) / np.maximum(trackSize[None, :, :], 1))).max(axis=2)
        allowed &= ~known | (change <= math.log(MAXSIZERATIO))
        cost += np.where(known, (change / 0.3) ** 2, 0)

        rows, columns = np.nonzero(allowed)
        matches, usedTracks = {}, set()
        for k in np.argsort(cost[rows, columns], kind="stable"):
            row, column = int(rows[k]), int(columns[k])
            if row not in matches and column not in usedTracks:
                matches[row] = (self.tracks[column], bool(bounced[row, column]))
                usedTracks.add(column)
        return matches

    # Crops the box out of the frame and converts it to the classifier's input format
    def prepareCrop(self, frame, box):
        (x, y, w, h) = box
        croppedImg = frame[y:y+h, x:x+w]
        resizedImg = cv2.resize(croppedImg, (224, 224))
        rgbImg = cv2.cvtColor(resizedImg, cv2.COLOR_BGR2RGB)
        return np.expand_dims(rgbImg.astype(np.float32) / 255.0, axis=0)

    # Asks for classifications of the tracks that need one most. Requests that haven't started are taken back first,
    # so every frame the choice is made again with fresh crops
    def requestLabels(self, tracks, frame):
        waiting = set(self.worker.takeBack())
        for track in self.tracks:
            if track.track_id in waiting:
                track.pending = False
                track.next_classify = track.frames_seen

        due = [track for track in tracks if track.frames_seen >= track.next_classify and not track.pending]
        due.sort(key=self.labelPriority)
        for i, track in enumerate(due):
            if not self.worker.hasRoom():
                self.skipped += len(due) - i
                break
            tPrepStart = perf_counter()
            data = self.prepareCrop(frame, track.box)
            self.prepTime += perf_counter() - tPrepStart
            self.worker.submit(track.track_id, self.frameCount, data)
            track.pending = True
            track.next_classify = track.frames_seen + CLASSIFYINTERVAL

    # Lowest goes first: labels to confirm (there are only a few), then moving before still, then never labelled before labelled, then the longest wait
    def labelPriority(self, track):
        return (not track.needsConfirming, not track.hasMoved(), track.label is not None, track.next_classify - track.frames_seen)

    # Gives finished classifications to their tracks, results for deleted tracks are ignored
    def applyResults(self, cats):
        results = self.worker.getResults()
        if not results:
            return
        tracksById = {track.track_id: track for track in self.tracks}
        for trackId, submittedFrame, classId, confidence in results:
            track = tracksById.get(trackId)
            if track is None:
                continue
            track.label = cats[classId]
            track.confidence = confidence
            track.pending = False
            self.confirmLabel(track)
            delay = self.frameCount - submittedFrame
            self.labelsApplied += 1
            self.labelDelayTotal += delay
            self.labelDelayMax = max(self.labelDelayMax, delay)

    # Decides which label is shown. A confirmed label stays until enough answers in a row disagree with it
    def confirmLabel(self, track):
        confident = track.confidence > self.minConfidence
        if not confident:
            track.candidate, track.agreeing = None, 0
        elif track.label == track.candidate:
            track.agreeing += 1
        else:
            track.candidate, track.agreeing = track.label, 1

        if confident and (track.agreeing >= self.confirmations or track.label == track.shownLabel):
            track.shownLabel, track.shownConfidence, track.disagreeing = track.label, track.confidence, 0
        elif track.shownLabel is not None:
            track.disagreeing += 1
            if track.disagreeing >= self.confirmations:
                track.shownLabel, track.shownConfidence, track.disagreeing = None, None, 0

        track.needsConfirming = confident and track.label != track.shownLabel
        if track.needsConfirming:
            track.next_classify = min(track.next_classify, track.frames_seen + CONFIRMINTERVAL)

    def totalTracks(self):
        return self.next_track_id

    def createTrack(self, time, measurement):
        newTrack = trackClass(track_id=self.next_track_id, filter=KalmanFilter(time, measurement.x, measurement.y, measurement.sigma))
        self.next_track_id += 1
        self.tracks.append(newTrack)
        return newTrack


@dataclass
class trackClass:
    track_id: int
    filter: KalmanFilter
    box: tuple[int, int, int, int] | None = None
    # The latest answer of the classifier
    label: str | None = None
    confidence: float | None = None
    # The confirmed label, the one that is shown on screen
    shownLabel: str | None = None
    shownConfidence: float | None = None
    # How many answers in a row agree on a new label, and disagree with the confirmed one
    candidate: str | None = None
    agreeing: int = 0
    disagreeing: int = 0
    needsConfirming: bool = False
    frames_seen: int = 0
    next_classify: int = MINFRAMESTOCLASSIFY
    pending: bool = False

    def __post_init__(self):
        self.startX, self.startY = self.filter.x, self.filter.y

    def hasMoved(self):
        size = math.sqrt(self.box[2] * self.box[3]) if self.box else 0
        return math.hypot(self.filter.x - self.startX, self.filter.y - self.startY) > MOVEDSIZES * size
