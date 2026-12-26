import threading
import time
from collections import deque

import cv2


# Reads the video in its own thread so the next frame is ready when the main loop needs it.
# Files never drop frames, a live camera only keeps the newest frame so the delay stays low.
class VideoReader:
    def __init__(self, cam, live, maxQueue=4):
        self.cam = cam
        self.live = live
        self.maxQueue = maxQueue
        self.frames = deque()
        self.condition = threading.Condition()
        self.ended = False
        self.stopping = False
        self.error = None
        self.decodeTime = 0.0
        self.droppedFrames = 0
        self.lastTime = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    # When the frame was taken, in seconds. Files use the time stored in the video, a camera uses the clock
    def frameTime(self):
        if self.live:
            return time.monotonic()
        frameTime = self.cam.get(cv2.CAP_PROP_POS_MSEC) / 1000
        # Some files have no usable times, then the frame rate is used
        if self.lastTime is not None and frameTime <= self.lastTime:
            frameTime = self.lastTime + 1 / (self.cam.get(cv2.CAP_PROP_FPS) or 30)
        self.lastTime = frameTime
        return frameTime

    def run(self):
        try:
            while not self.stopping:
                tStart = time.time()
                ret, frame = self.cam.read()
                self.decodeTime += time.time() - tStart
                if not ret:
                    break
                frameTime = self.frameTime()
                with self.condition:
                    if self.live:
                        self.droppedFrames += len(self.frames)
                        self.frames.clear()
                    else:
                        while len(self.frames) >= self.maxQueue and not self.stopping:
                            self.condition.wait()
                    self.frames.append((frame, frameTime))
                    self.condition.notify_all()
        except Exception as error:
            self.error = error
        finally:
            with self.condition:
                self.ended = True
                self.condition.notify_all()

    # Works like cam.read(), but also returns the time of the frame. Waits for a frame, returns (False, None, None) at the end
    def read(self):
        with self.condition:
            while not self.frames and not self.ended:
                self.condition.wait()
            if self.frames:
                frame, frameTime = self.frames.popleft()
                self.condition.notify_all()
                return True, frame, frameTime
        if self.error is not None:
            raise RuntimeError("The video thread failed") from self.error
        return False, None, None

    def stop(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        self.thread.join(timeout=5)
