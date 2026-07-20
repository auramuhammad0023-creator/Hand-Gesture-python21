"""
Hand Gesture Particle Effects (Ultra Smooth Edition)
===================================================
Detects hand gestures via webcam using MediaPipe and renders
interactive particle animations with spring physics, color morphing,
and transition explosions.

Gestures:
  ✋ Open Hand  → Swirling fireflies vortex
  🤟 Finger Gun → Rotating planet Saturn
  ✌️ Peace Sign → Floating "I LOVE YOU" text (neon blue/cyan)
  ✊ Fist        → Beating Heart
  None          → Swirling Galaxy (idle state)

Controls:
  Q / ESC → Quit
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
import random
import threading

# ─── CONFIG ──────────────────────────────────────────────────────────────
NUM_PARTICLES = 900
PARTICLE_RADIUS = 2

# Physics coefficients (tuned for extremely snappy 0.2-second morphing transitions)
SPRING_CONST = 0.25         # very high = extremely fast snap
DAMPING = 0.65              # very low = heavy braking (zero wobble)
COLOR_LERP_SPEED = 0.25     # color morphs instantly
BG_COLOR = (15, 12, 18)     # dark background (tinted purple)
TRAIL_ALPHA = 0.16          # shorter trails to keep the fast transitions crisp



SCATTER_RADIUS = 130
GALAXY_RADIUS = 240


# ─── GESTURE SMOOTHER ───────────────────────────────────────────────────
class GestureSmoother:
    """Smoothes classification over time to prevent flickering."""
    def __init__(self, size=3):
        self.size = size
        self.history = ["none"] * size


    def update(self, new_gesture):
        self.history.pop(0)
        self.history.append(new_gesture)
        # Return majority vote
        return max(set(self.history), key=self.history.count)


# ─── THREADED GESTURE DETECTOR ──────────────────────────────────────────
class ThreadedDetector:
    """Runs MediaPipe hand detection in a separate thread to keep rendering at 60 FPS."""
    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6,
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Shared variables
        self.frame = None
        self.running = True
        self.gesture = "none"
        self.center = None
        self.hand_landmarks = None
        
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run_detection, daemon=True)
        self.thread.start()

    def update_frame(self, frame):
        with self.lock:
            self.frame = frame.copy()

    def _run_detection(self):
        while self.running:
            local_frame = None
            with self.lock:
                if self.frame is not None:
                    local_frame = self.frame.copy()
            
            if local_frame is None:
                time.sleep(0.01)
                continue

            rgb = cv2.cvtColor(local_frame, cv2.COLOR_BGR2RGB)
            results = self.hands.process(rgb)
            h, w, _ = local_frame.shape

            if not results.multi_hand_landmarks:
                with self.lock:
                    self.gesture = "none"
                    self.center = None
                    self.hand_landmarks = None
                time.sleep(0.01)
                continue

            hand = results.multi_hand_landmarks[0]
            lm = hand.landmark

            # Calculate smooth center of the hand
            cx = int(sum(l.x for l in lm) / len(lm) * w)
            cy = int(sum(l.y for l in lm) / len(lm) * h)

            # Detect fingers
            thumb = abs(lm[4].x - lm[17].x) > 0.12
            index = lm[8].y < lm[6].y
            middle = lm[12].y < lm[10].y
            ring = lm[16].y < lm[14].y
            pinky = lm[20].y < lm[18].y

            fingers_up = sum([thumb, index, middle, ring, pinky])

            # Detect finger combinations for extra gestures (OK & Rock)
            index_thumb_dist = math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)
            is_ok = (index_thumb_dist < 0.045) and middle and ring and pinky
            is_rock = index and pinky and not middle and not ring

            # Classification
            if is_ok:
                gesture = "ok"          # OK Sign -> Butterfly
            elif is_rock:
                gesture = "rock"        # Rock Sign -> Sparkler Fountain
            elif fingers_up >= 4:
                gesture = "open"        # open hand -> swarm
            elif index and middle and not ring and not pinky:
                gesture = "peace"       # peace -> I LOVE YOU text
            elif index and not middle and not ring and not pinky:
                gesture = "gun"         # finger gun -> Saturn
            elif fingers_up <= 1 and not index and not middle:
                gesture = "fist"        # fist -> heart
            else:
                gesture = "open"

            with self.lock:
                self.gesture = gesture
                self.center = (cx, cy)
                self.hand_landmarks = hand

            # Slight sleep to release CPU core
            time.sleep(0.01)

    def get_results(self):
        with self.lock:
            return self.gesture, self.center, self.hand_landmarks

    def close(self):
        self.running = False
        if self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.hands.close()


# ─── STATIC LOCAL SHAPE SETUP ───────────────────────────────────────────

def get_text_local_points(text="I LOVE YOU", n=NUM_PARTICLES, scale=2.2):
    """Draws text once and generates N coordinates sorted to preserve sharp shapes."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    thickness = 5  # Thicker lines for defined particle shape
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    img = np.zeros((th + baseline + 40, tw + 40), dtype=np.uint8)
    cv2.putText(img, text, (20, th + 20), font, scale, 255, thickness)
    ys, xs = np.where(img > 0)
    if len(xs) == 0:
        return [(0, 0)] * n
    
    # Center points around (0, 0)
    cx = tw // 2 + 20
    cy = th // 2 + 20
    ox = xs - cx
    oy = ys - cy
    
    # Sort points lexically to map particles in order of text flow (makes shapes extremely defined)
    sort_idx = np.lexsort((oy, ox))
    ox = ox[sort_idx]
    oy = oy[sort_idx]
    
    # Sample uniformly
    indices = np.linspace(0, len(xs) - 1, n, dtype=int)
    return list(zip(ox[indices], oy[indices]))


# ─── PARTICLE SYSTEM ────────────────────────────────────────────────────

class Particle:
    __slots__ = (
        "idx", "x", "y", "tx", "ty", "vx", "vy", "size",
        "r", "g", "b", "tr", "tg", "tb",
        "swarm_r", "swarm_angle", "swarm_speed",
        "saturn_is_ring", "saturn_r", "saturn_angle", "saturn_ring_angle",
        "heart_t", "galaxy_r", "galaxy_angle",
        "butterfly_t", "fountain_angle", "fountain_speed", "fountain_dist"
    )


    def __init__(self, idx, w, h):
        self.idx = idx
        self.x = float(random.randint(0, w))
        self.y = float(random.randint(0, h))
        self.tx = self.x
        self.ty = self.y
        self.vx = 0.0
        self.vy = 0.0
        self.size = random.randint(1, PARTICLE_RADIUS + 1)

        # Start white
        self.r = 255.0
        self.g = 255.0
        self.b = 255.0
        self.tr = 255.0
        self.tg = 255.0
        self.tb = 255.0

        # Precompute Swarm properties (orbits)
        self.swarm_r = random.uniform(20, SCATTER_RADIUS)
        self.swarm_angle = random.uniform(0, 2 * math.pi)
        self.swarm_speed = random.uniform(0.02, 0.06) * random.choice([-1, 1])

        # Precompute Saturn properties
        # 40% body, 60% ring
        self.saturn_is_ring = (idx >= int(NUM_PARTICLES * 0.4))
        if not self.saturn_is_ring:
            ratio = idx / (NUM_PARTICLES * 0.4)
            self.saturn_r = 65.0 * math.sqrt(ratio)
            self.saturn_angle = idx * 2.39996  # Golden angle
        else:
            ring_idx = idx - int(NUM_PARTICLES * 0.4)
            total_ring = NUM_PARTICLES - int(NUM_PARTICLES * 0.4)
            self.saturn_ring_angle = 2 * math.pi * ring_idx / total_ring

        # Precompute Heart properties
        self.heart_t = 2 * math.pi * idx / NUM_PARTICLES

        # Precompute Galaxy (Idle) properties
        ratio = idx / NUM_PARTICLES
        self.galaxy_r = GALAXY_RADIUS * math.sqrt(ratio) + random.uniform(-10, 10)
        self.galaxy_angle = 5.0 * math.pi * ratio + random.uniform(0, 0.5)

        # Precompute Butterfly & Sparkler Fountain properties
        self.butterfly_t = 2.0 * math.pi * idx / NUM_PARTICLES
        # Upward cone for fountain sparks (-85 deg to -15 deg)
        self.fountain_angle = random.uniform(-math.pi * 0.85, -math.pi * 0.15)
        self.fountain_speed = random.uniform(3.0, 7.5)
        self.fountain_dist = random.uniform(0.0, 180.0)


    def trigger_burst(self):
        """Adds a tiny pop force on shape transition, settling almost instantly."""
        angle = random.uniform(0, 2 * math.pi)
        speed = random.uniform(1.0, 2.2)
        self.vx += speed * math.cos(angle)
        self.vy += speed * math.sin(angle)


    def set_target_color(self, gesture):
        """Sets target color based on active gesture (BGR)."""
        if gesture == "none":
            # Galaxy: Cosmic purple and magenta
            if self.idx % 2 == 0:
                self.tb, self.tg, self.tr = 200, 30, 120  # Purple-blue
            else:
                self.tb, self.tg, self.tr = 140, 20, 220  # Neon Pink
        elif gesture == "open":
            # Swarm: Aurora green and cyan
            if self.idx % 2 == 0:
                self.tb, self.tg, self.tr = 255, 230, 0   # Cyan
            else:
                self.tb, self.tg, self.tr = 120, 255, 50  # Green
        elif gesture == "gun":
            # Saturn
            if not self.saturn_is_ring:
                self.tb, self.tg, self.tr = 30, 140, 255  # Warm Gold
            else:
                self.tb, self.tg, self.tr = 255, 240, 220  # Ice white-blue
        elif gesture == "peace":
            # I LOVE YOU Text: Electric Blue/Cyan (matching video exactly)
            if self.idx % 2 == 0:
                self.tb, self.tg, self.tr = 255, 220, 0   # Cyan-blue BGR
            else:
                self.tb, self.tg, self.tr = 255, 170, 0   # Electric blue BGR
        elif gesture == "fist":
            # Heart: Fire red & hot pink
            if self.idx % 2 == 0:
                self.tb, self.tg, self.tr = 30, 30, 255    # Red
            else:
                self.tb, self.tg, self.tr = 100, 20, 230   # Deep pink
        elif gesture == "ok":
            # Butterfly: Neon Purple & Emerald Green
            if self.idx % 2 == 0:
                self.tb, self.tg, self.tr = 180, 20, 220   # Purple
            else:
                self.tb, self.tg, self.tr = 200, 255, 0    # Emerald Green
        elif gesture == "rock":
            # Sparkler Fountain: Warm Orange & White Sparks
            if self.idx % 3 == 0:
                self.tb, self.tg, self.tr = 255, 255, 255  # White
            else:
                self.tb, self.tg, self.tr = 0, 110, 255    # Orange


    def update(self, gesture, cx, cy, f, text_pts):
        # 1. Update Target Coordinates


        if gesture == "none":
            angle = self.galaxy_angle + f * 0.006
            dx = self.galaxy_r * math.cos(angle)
            dy = self.galaxy_r * math.sin(angle)
            self.tx = cx + dx
            self.ty = cy + dy
        elif gesture == "open":
            angle = self.swarm_angle + f * self.swarm_speed
            dx = self.swarm_r * math.cos(angle)
            dy = self.swarm_r * math.sin(angle)
            self.tx = cx + dx
            self.ty = cy + dy
        elif gesture == "gun":
            if not self.saturn_is_ring:
                dx = self.saturn_r * math.cos(self.saturn_angle)
                dy = self.saturn_r * math.sin(self.saturn_angle)
            else:
                angle = self.saturn_ring_angle + f * 0.02
                rx = 125.0 * math.cos(angle)
                ry = 38.0 * math.sin(angle)
                tilt = math.radians(24)
                dx = rx * math.cos(tilt) - ry * math.sin(tilt)
                dy = rx * math.sin(tilt) + ry * math.cos(tilt)
            self.tx = cx + dx
            self.ty = cy + dy
        elif gesture == "peace":
            # Floating waving text
            ldx, ldy = text_pts[self.idx]
            dy_wave = ldy + 9 * math.sin(ldx * 0.025 + f * 0.15)
            self.tx = cx + ldx
            self.ty = cy + dy_wave
        elif gesture == "fist":
            # Beating heart
            t = self.heart_t
            x = 16 * (math.sin(t) ** 3)
            y = -(13 * math.cos(t) - 5 * math.cos(2*t) - 2 * math.cos(3*t) - math.cos(4*t))
            pulse = 1.0 + 0.08 * math.sin(f * 0.15)
            if math.sin(f * 0.15) > 0.7:
                pulse += 0.04
            scale = 145.0 * pulse
            dx = x * scale / 16
            dy = y * scale / 16
            self.tx = cx + dx
            self.ty = cy + dy
        elif gesture == "ok":
            # Animated Butterfly flapping wings (Fay's Butterfly Curve)
            t = self.butterfly_t
            r = math.exp(math.cos(t)) - 2 * math.cos(4*t) + (math.sin(t/12) ** 5)
            scale = 35.0
            x = r * math.sin(t) * scale
            y = -r * math.cos(t) * scale
            
            # Dynamic wing flap speed based on frame count
            flap = 0.25 + 0.75 * abs(math.sin(f * 0.18))
            dx = x * flap
            dy = y
            self.tx = cx + dx
            self.ty = cy + dy
        elif gesture == "rock":
            # Sparkler Fountain: updates distance and loops back to center
            self.fountain_dist += self.fountain_speed
            if self.fountain_dist > 180.0:
                self.fountain_dist = 0.0
            
            dx = self.fountain_dist * math.cos(self.fountain_angle)
            dy = self.fountain_dist * math.sin(self.fountain_angle)
            self.tx = cx + dx
            self.ty = cy + dy


        # 2. Physics: Damped Spring System
        ax = (self.tx - self.x) * SPRING_CONST
        ay = (self.ty - self.y) * SPRING_CONST
        
        self.vx = (self.vx + ax) * DAMPING
        self.vy = (self.vy + ay) * DAMPING
        
        self.x += self.vx
        self.y += self.vy

        # 3. Smooth color morphing
        self.b += (self.tb - self.b) * COLOR_LERP_SPEED
        self.g += (self.tg - self.g) * COLOR_LERP_SPEED
        self.r += (self.tr - self.r) * COLOR_LERP_SPEED


class ParticleSystem:
    def __init__(self, n, w, h):
        self.particles = [Particle(i, w, h) for i in range(n)]
        self.w = w
        self.h = h
        self.text_pts = get_text_local_points("I LOVE YOU", n)

    def trigger_transition(self, gesture):
        for p in self.particles:
            p.set_target_color(gesture)

    def update(self, gesture, cx, cy, f):
        for p in self.particles:
            p.update(gesture, cx, cy, f, self.text_pts)



    def draw(self, canvas):
        for p in self.particles:
            ix, iy = int(p.x), int(p.y)
            if 0 <= ix < self.w and 0 <= iy < self.h:
                color = (int(p.b), int(p.g), int(p.r))
                cv2.circle(canvas, (ix, iy), p.size, color, -1)


# ─── HUD OVERLAY ────────────────────────────────────────────────────────

def draw_hud(frame, gesture, fps):
    labels = {
        "open": "Open Hand  ~  Aurora Swarm",
        "gun": "Finger Gun  ~  Saturn",
        "peace": "Peace  ~  I LOVE YOU",
        "fist": "Fist  →  Beating Heart",
        "ok": "OK Sign  ~  Flapping Butterfly",
        "rock": "Rock Sign  ~  Sparkler Fountain",
        "none": "Galaxy Core (Idle)",
    }

    label = labels.get(gesture, "")
    h, w = frame.shape[:2]

    # Translucent HUD bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 52), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, label, (18, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.0f}", (w - 120, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 220), 2, cv2.LINE_AA)


# ─── MAIN PROGRAM LOOP ──────────────────────────────────────────────────

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Cannot open webcam. Check camera permissions.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Start threaded detector
    detector = ThreadedDetector()
    smoother = GestureSmoother()
    ps = ParticleSystem(NUM_PARTICLES, w, h)

    ps.trigger_transition("none")

    active_gesture = "none"
    prev_active_gesture = "none"
    frame_count = 0
    prev_time = time.time()
    
    trail_canvas = np.zeros((h, w, 3), dtype=np.uint8)

    # Initialize windows and position them side-by-side
    cv2.namedWindow("Camera Feed", cv2.WINDOW_NORMAL)
    cv2.namedWindow("Particle Canvas", cv2.WINDOW_NORMAL)

    cv2.resizeWindow("Camera Feed", 480, 360)
    cv2.resizeWindow("Particle Canvas", 800, 600)
    cv2.moveWindow("Camera Feed", 50, 150)
    cv2.moveWindow("Particle Canvas", 550, 150)


    print(f"Webcam running: {w}x{h}")
    print("Gestures: Open Hand (Swarm) | Gun (Saturn) | Peace (I LOVE YOU) | Fist (Heart)")
    print("Press Q or ESC on any window to exit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        # Update the background detection thread with the new frame
        detector.update_frame(frame)

        # Retrieve latest results from detector thread immediately
        raw_gesture, center, hand_landmarks = detector.get_results()
        active_gesture = smoother.update(raw_gesture)

        # Trigger color updates on transition
        gesture_changed = (active_gesture != prev_active_gesture)
        if gesture_changed:
            ps.trigger_transition(active_gesture)
            prev_active_gesture = active_gesture


        # Set tracking anchor coordinates
        if active_gesture == "none" or center is None:
            anchor_x, anchor_y = w // 2, h // 2
        else:
            anchor_x, anchor_y = center[0], center[1]

        # Draw hand landmarks (red dots, white skeleton) directly on main thread camera frame
        if hand_landmarks is not None:
            detector.mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                detector.mp_hands.HAND_CONNECTIONS,
                detector.mp_draw.DrawingSpec(color=(0, 0, 255), thickness=3, circle_radius=4),
                detector.mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2)
            )

        # Update particle positions and colors at a full 60 FPS
        ps.update(active_gesture, anchor_x, anchor_y, frame_count)
        frame_count += 1



        # Render particles trail
        trail_canvas = (trail_canvas * (1 - TRAIL_ALPHA)).astype(np.uint8)
        ps.draw(trail_canvas)

        # Calculate Frame Rate
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-9)
        prev_time = now

        # Draw HUD ONLY on the Camera Feed window
        camera_display = frame.copy()
        draw_hud(camera_display, active_gesture, fps)

        # Show windows
        cv2.imshow("Camera Feed", camera_display)
        cv2.imshow("Particle Canvas", trail_canvas)

        # Small delay to throttle execution slightly and avoid high GPU/CPU spin
        key = cv2.waitKey(12) & 0xFF
        if key in (ord("q"), 27):
            break

    detector.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
