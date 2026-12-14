"""Real-time sign language recognition from a webcam.

Pipeline: camera -> landmark thread -> classifier thread -> majority vote.
Press Esc to quit.
"""
import queue
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = Path(__file__).with_name("dense_97_200_64_218_words_new.h5")
WORDS = """
a able absorb afraid airplane almost also amazing ancient angry announce
appreciate ashamed ask attack awake b bad balcony beg bend big blank
blender blink blow brake bring c calm care carry clever cold comb come
complain conceive concentrate confess consider continue coordinate copy
cost crazy crooked cry cure cute d daily damn dangerous deep difficult dip
dirty distract dizzy double doubtful dream drink dumb e early eat empty
energetic every f famous fan fantastic fast female find foolish future g
general generous gentle get give glad go good greedy grow h happen hate
hear hence honest hungry i impatient impossible impress incorrect increase
inferior insist insult intelligent internal inward isolate j jealous k key
kiss knock know l left_side lick lock look m mad male material mild
military miserable modern monthly n natural negative neglect neutral new
nice normal not now o observe occasionally old only order original outdoors
p particular pass past perfume picture positive possible proud q r razor
refuse regular repeat reserve respect return right_side rigid roof round s
sad salute save say search second sell send shiny shoot short_height shower
shy silly sink slow small smile sniff speak stairs stare sticky stiff stir
stop straight strong subtle swallow t telephone tell thick thin toothbrush
u v w wall weak win x y z
""".split()

FRAME_WIDTH, FRAME_HEIGHT, CAMERA_FPS = 640, 480, 30
FRAME_SKIP = 2  # send every second frame for recognition
FEATURE_COUNT = 135  # two hands (63 each) and three pose points (9)
HAND_SIZE = 63
POSE_POINTS = (0, 11, 12)  # nose and both shoulders
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, YELLOW = (0, 255, 0), (0, 0, 255), (0, 255, 255)
ORANGE, BLUE, WHITE = (0, 165, 255), (255, 165, 0), (255, 255, 255)


def extract_features(pose_results, hand_results):
    """Build the model input vector.

    Returns:
        A tuple of (features, whether any hand was found).
    """
    features = np.zeros(FEATURE_COUNT, dtype=np.float32)
    hands = hand_results.multi_hand_landmarks or []
    for hand in hands:
        points = [[p.x, p.y, p.z] for p in hand.landmark]
        # The wrist (landmark 0) decides which half of the frame it is in.
        start = 0 if hand.landmark[0].x < 0.5 else HAND_SIZE
        features[start:start + HAND_SIZE] = np.ravel(points)

    if pose_results.pose_landmarks:
        landmarks = pose_results.pose_landmarks.landmark
        points = [landmarks[i] for i in POSE_POINTS]
        features[2 * HAND_SIZE:] = np.ravel([[p.x, p.y, p.z] for p in points])
    return features, bool(hands)


def select_word(predictions, min_confidence=75.0):
    """Pick one word from a batch of (word, confidence) predictions.

    A word seen at least three times wins on frequency. Otherwise any word
    with a single confident prediction can win. Ties are broken by the
    highest average confidence. Returns "" if nothing qualifies.
    """
    if not predictions:
        return ""

    scores = {}
    for word, confidence in predictions:
        scores.setdefault(word, []).append(confidence)

    def best(candidates):
        return max(candidates, key=lambda w: np.mean(scores[w]), default="")

    counts = Counter(word for word, _ in predictions)
    top_count = max(counts.values())
    total = len(predictions)

    if total <= 2 or top_count <= 2:
        return best(w for w in scores if max(scores[w]) > min_confidence)

    frequent = [w for w, count in counts.items() if count == top_count]
    confident = [w for w in frequent if np.mean(scores[w]) >= min_confidence]
    if confident:
        return best(confident)
    return best(frequent) if top_count >= total // 2 - 1 else ""


def put_if_room(target, item):
    """Add an item to a bounded queue, dropping it if the queue is full."""
    try:
        target.put_nowait(item)
    except queue.Full:
        pass


class RecognitionPipeline:
    """Run landmark detection and classification on background threads."""

    def __init__(self, model):
        self.model = model
        self.frames = queue.Queue(maxsize=5)
        self.features = queue.Queue(maxsize=10)
        self.results = queue.Queue(maxsize=10)
        self._stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._detect_landmarks),
            threading.Thread(target=self._classify),
        ]

    def __enter__(self):
        for thread in self._threads:
            thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        for thread in self._threads:
            thread.join()

    def submit(self, frame_rgb):
        """Queue an RGB frame for recognition."""
        put_if_room(self.frames, frame_rgb)

    def poll(self):
        """Yield finished results: (word, confidence), or None for no hand."""
        while not self.results.empty():
            yield self.results.get_nowait()

    def _consume(self, source):
        """Yield items from a queue until the pipeline is stopped."""
        while not self._stop.is_set():
            try:
                yield source.get(timeout=0.5)
            except queue.Empty:
                continue

    def _detect_landmarks(self):
        options = {
            "model_complexity": 0,
            "min_detection_confidence": 0.3,
            "min_tracking_confidence": 0.3,
        }
        with mp.solutions.pose.Pose(**options) as pose, \
                mp.solutions.hands.Hands(max_num_hands=2, **options) as hands:
            for frame in self._consume(self.frames):
                item = extract_features(
                    pose.process(frame), hands.process(frame)
                )
                put_if_room(self.features, item)

    def _classify(self):
        for features, hand_found in self._consume(self.features):
            result = None
            if hand_found:
                scores = self.model.predict(features[None], verbose=0)[0]
                index = int(np.argmax(scores))
                result = (WORDS[index], float(scores[index]) * 100)
            put_if_room(self.results, result)


class SignCollector:
    """State machine that alternates between collecting and displaying."""

    COLLECT_SECONDS = 1.5
    DISPLAY_SECONDS = 1.5
    MIN_PREDICTIONS = 3

    def __init__(self):
        self.predictions = []
        self.word = ""
        self.hand_present = False
        self.collect_start = None
        self.display_start = None

    def add(self, result):
        """Record one pipeline result."""
        self.hand_present = result is not None
        if self.hand_present and self.collect_start is not None:
            self.predictions.append(result)

    def update(self, now, paused):
        """Advance the collection and display timers."""
        if (self.display_start is not None
                and now - self.display_start >= self.DISPLAY_SECONDS):
            self.display_start = None

        if not self.hand_present:
            self._reset_collection()
        elif paused:
            return
        elif self.collect_start is None:
            if self.display_start is None:
                self.collect_start = now
        elif now - self.collect_start >= self.COLLECT_SECONDS:
            if len(self.predictions) >= self.MIN_PREDICTIONS:
                self.word = select_word(self.predictions)
                self.display_start = now
            self._reset_collection()

    def status(self, now, paused):
        """Return the status line and its colour."""
        if paused:
            return "Prediction Paused", RED
        if not self.hand_present:
            return "No Hand Detected", RED
        if self.collect_start is not None:
            left = max(0, self.COLLECT_SECONDS - (now - self.collect_start))
            count = len(self.predictions)
            return f"Collecting: {left:.1f}s ({count})", YELLOW
        if self.display_start is not None and self.word:
            left = max(0, self.DISPLAY_SECONDS - (now - self.display_start))
            return f"Prediction: {self.word} ({left:.1f}s)", GREEN
        return "", GREEN

    def _reset_collection(self):
        self.collect_start = None
        self.predictions = []


class FramingMonitor:
    """Check the user's position and control the digital zoom."""

    CHECK_SECONDS = 0.5
    TOO_CLOSE, TOO_FAR = 1.0, 1.3  # estimated distances
    MAX_ZOOM, ZOOM_STEP = 2.5, 0.02

    def __init__(self):
        self.scale = self.target_scale = 1.0
        self.too_close = False
        self.head_hint = None
        self._last_check = 0.0

    @property
    def alert(self):
        """Return the message to show the user, if any."""
        if self.too_close:
            return "Please move back for better detection"
        if self.head_hint:
            return f"Please {self.head_hint} for better detection"
        return None

    @property
    def paused(self):
        """Whether recognition should pause until the user repositions."""
        return self.too_close or self.head_hint is not None

    def check(self, pose_results, now):
        """Re-evaluate head position and distance at a fixed interval."""
        if (now - self._last_check < self.CHECK_SECONDS
                or not pose_results.pose_landmarks):
            return
        self._last_check = now
        landmarks = pose_results.pose_landmarks.landmark
        self._check_head(landmarks[0])
        self._check_distance(landmarks[11], landmarks[12])

    def apply_zoom(self, frame):
        """Move one step towards the target zoom and crop the frame."""
        change = self.target_scale - self.scale
        self.scale += max(-self.ZOOM_STEP, min(self.ZOOM_STEP, change))
        if self.scale <= 1.0:
            return frame
        height, width = frame.shape[:2]
        crop_w, crop_h = int(width / self.scale), int(height / self.scale)
        x, y = (width - crop_w) // 2, (height - crop_h) // 2
        return cv2.resize(frame[y:y + crop_h, x:x + crop_w], (width, height))

    def _check_head(self, nose):
        self.head_hint = None
        if nose.visibility < 0.7:
            return
        if nose.y < 0.1:
            self.head_hint = "Move down"
        elif nose.y > 0.4:
            self.head_hint = "Move up"

    def _check_distance(self, left, right):
        width = abs(left.x - right.x)
        if min(left.visibility, right.visibility) < 0.5 or width == 0:
            return
        distance = 0.4 / width  # 0.4 is the reference shoulder width
        self.too_close = distance <= self.TOO_CLOSE
        zoom = 1.0 + max(0.0, distance - self.TOO_FAR) * 0.75
        self.target_scale = min(zoom, self.MAX_ZOOM)


def put_text(frame, text, position, color, scale=0.7):
    """Draw text on the frame."""
    cv2.putText(frame, text, position, FONT, scale, color, 2)


def draw_overlay(frame, collector, monitor, fps, now):
    """Draw the frame rate, status, zoom level and alerts."""
    height, width = frame.shape[:2]
    status, color = collector.status(now, monitor.paused)
    put_text(frame, f"FPS: {fps:.1f}", (10, 30), GREEN)
    put_text(frame, status, (10, 60), color)
    if monitor.scale > 1.0:
        zoom = f"Zoom: {monitor.scale - 1:.0%}"
        put_text(frame, zoom, (width - 150, 30), BLUE)
    if monitor.alert:
        cv2.rectangle(
            frame, (20, height - 60), (width - 20, height - 20), ORANGE, -1
        )
        put_text(frame, monitor.alert, (40, height - 33), WHITE, 0.6)


def open_camera():
    """Open and configure the default webcam."""
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        raise RuntimeError("Cannot open camera")
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    return camera


def run(camera, pipeline, pose):
    """Process camera frames until Esc is pressed."""
    collector, monitor = SignCollector(), FramingMonitor()
    frame_times = deque(maxlen=30)
    frame_number = 0
    while camera.isOpened():
        ok, frame = camera.read()
        if not ok:
            time.sleep(0.1)
            continue
        now = time.time()
        frame_times.append(now)
        frame = cv2.flip(frame, 1)

        if frame_number % FRAME_SKIP == 0:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pipeline.submit(frame_rgb)
            if frame_number % (2 * FRAME_SKIP) == 0:
                monitor.check(pose.process(frame_rgb), now)

        for result in pipeline.poll():
            if not monitor.paused:
                collector.add(result)
        collector.update(now, monitor.paused)

        elapsed = now - frame_times[0]
        fps = (len(frame_times) - 1) / elapsed if elapsed else 0.0
        display = monitor.apply_zoom(frame)
        draw_overlay(display, collector, monitor, fps, now)
        cv2.imshow("Sign Language Recognition", display)
        frame_number += 1
        if cv2.waitKey(1) & 0xFF == 27:  # Esc
            break


def main():
    """Load the model, open the camera and start recognising."""
    model = load_model(MODEL_PATH, compile=False)
    camera = open_camera()
    try:
        with RecognitionPipeline(model) as pipeline, \
                mp.solutions.pose.Pose(model_complexity=0) as pose:
            run(camera, pipeline, pose)
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
