import ast
import os
import queue
import sys
import threading
import time

import mlx.core as mx
import numpy as np


# Each loader returns a function that classifies one crop (NHWC, RGB, 0 to 1) and the list of names.
# The function gives the number of the best name and its confidence in percent

# Stops with a clear message when a model hasn't been downloaded
def checkModel(path):
    if not os.path.isfile(path):
        sys.exit(f"Can't find the model {path}. The README says where to download it")


# CLIP compares the crop with the descriptions in clipLabels.npz, see makeClipLabels.py
def loadClipClassifier():
    from clipModel import CLIPFOLDER, ClipImage, loadClip

    checkModel(f"{CLIPFOLDER}/weights.npz")
    labels = np.load("clipLabels.npz", allow_pickle=False)
    names = [str(name) for name in labels["names"]]
    embeddings = mx.array(labels["embeddings"])
    model = loadClip(ClipImage())

    def classify(img):
        probabilities = mx.softmax(100 * model(mx.array(img)) @ embeddings.T, axis=-1)[0]
        # Descriptions after the names are background. They only take confidence away from the names
        named = probabilities[:len(names)]
        best = mx.argmax(named)
        confidence = named[best]
        mx.eval(best, confidence)
        return int(best.item()), confidence.item() * 100

    return classify, names


# ResNet50 knows the 1000 ImageNet categories in labels.txt
def loadResnetClassifier():
    checkModel("VisionModels/resnet50.safetensors")
    from mlxim.model import create_model

    # labels.txt is a dictionary of number: names, only the first name of each is used
    with open("labels.txt", "r") as f:
        labels = ast.literal_eval(f.read())
    names = [labels[i].split(',')[0] for i in range(len(labels))]
    model = create_model("resnet50", weights="VisionModels/resnet50.safetensors")
    model.eval()
    # Loads the weights now, newer MLX versions can't do it later from the classifier thread
    mx.eval(model.parameters())

    def classify(img):
        logits = model(mx.array(img))
        best = mx.argmax(logits, axis=-1)
        confidence = mx.softmax(logits, axis=-1)[0, best[0]]
        # Evaluating both together lets the GPU reuse its memory
        mx.eval(best, confidence)
        return int(best[0].item()), confidence.item() * 100

    return classify, names


def loadClassifier(name):
    loaders = {"clip": loadClipClassifier, "resnet50": loadResnetClassifier}
    if name not in loaders:
        raise ValueError(f"CLASSIFIER must be one of {list(loaders)}, not {name!r}")
    return loaders[name]()


# Runs the classifier in its own thread so it doesn't hold up the main loop.
# Only this thread may use the model once it has started.
class ClassifierWorker:
    def __init__(self, classify, maxQueue=4):
        self.classify = classify
        self.requests = queue.Queue(maxsize=maxQueue)
        self.results = queue.SimpleQueue()
        self.stopping = threading.Event()
        self.ready = threading.Event()
        self.error = None
        self.classifyTime = 0.0
        self.completed = 0
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()
        self.ready.wait()
        self.checkError()

    def run(self):
        try:
            # Warm up call, the first one is slow
            self.classify(np.zeros((1, 224, 224, 3), dtype=np.float32))
            self.ready.set()
            while not self.stopping.is_set():
                request = self.requests.get()
                if request is None:
                    break
                trackId, frameNumber, data = request
                tStart = time.time()
                classId, confidence = self.classify(data)
                self.classifyTime += time.time() - tStart
                self.completed += 1
                self.results.put((trackId, frameNumber, classId, confidence))
        except Exception as error:
            self.error = error
        finally:
            self.ready.set()

    def checkError(self):
        if self.error is not None:
            raise RuntimeError("The classifier thread failed") from self.error

    def hasRoom(self):
        return not self.requests.full()

    def submit(self, trackId, frameNumber, data):
        self.requests.put_nowait((trackId, frameNumber, data))

    # Removes the requests that haven't been started yet and returns their track ids
    def takeBack(self):
        trackIds = []
        try:
            while True:
                trackIds.append(self.requests.get_nowait()[0])
        except queue.Empty:
            return trackIds

    def getResults(self):
        self.checkError()
        results = []
        while not self.results.empty():
            results.append(self.results.get_nowait())
        return results

    # Requests that are still waiting are thrown away
    def stop(self):
        self.stopping.set()
        try:
            self.requests.put_nowait(None)
        except queue.Full:
            pass
        self.thread.join(timeout=5)
