"""The brain: decides what each gesture does and draws everything."""
import cv2
import numpy as np

import gestures as g
import shapes

COLOURS = [(0, 0, 255), (0, 140, 255), (0, 230, 255), (0, 200, 0),
           (255, 120, 0), (200, 0, 160), (180, 105, 255), (255, 255, 255), (0, 0, 0)]
HOLD_SECONDS = 3.0
QUICK_SECONDS = 1.0  # colour bar on the right
ERASER = 35
FONT = cv2.FONT_HERSHEY_SIMPLEX


class Drawing:
    def __init__(self, colour):
        self.strokes, self.colour = [], colour
        self.kind = None  # None = still 2D
        self.centre, self.radius, self.rx, self.ry = None, 0, -0.4, 0.6
        self.dims = np.ones(3)  # width, height, depth of the 3D shape

    def bounds(self):
        if self.kind:
            lo, hi = shapes.extent(self.kind, self.rx, self.ry, self.dims)
            return self.centre + lo * self.radius, self.centre + hi * self.radius
        pts = np.array([p for s in self.strokes for p in s])
        return pts.min(0), pts.max(0)

    def move(self, delta):
        self.strokes = [[p + delta for p in s] for s in self.strokes]
        if self.centre is not None:
            self.centre = self.centre + delta

    def scale(self, factor):
        lo, hi = self.bounds()
        mid = (lo + hi) / 2
        new = float(np.clip(factor, 30 / max(max(hi - lo), 1), 900 / max(max(hi - lo), 1)))
        self.strokes = [[mid + (p - mid) * new for p in s] for s in self.strokes]
        self.radius *= new

    def to_3d(self, kind):
        lo, hi = self.bounds()
        self.centre, self.radius = (lo + hi) / 2, max(hi - lo) / 2
        self.kind = kind

    def draw(self, img, pan):
        if self.kind:
            shapes.render(img, self.kind, self.centre + pan, self.radius, self.rx, self.ry, self.colour, self.dims)
            return
        for s in self.strokes:
            pts = (np.array(s) + pan).astype(np.int32)
            cv2.polylines(img, [pts], False, self.colour, 5, cv2.LINE_AA)


class TextBox:
    def __init__(self, pos, colour):
        self.pos, self.colour, self.size, self.text = pos, colour, 1.0, ""

    def bounds(self):
        (w, h), _ = cv2.getTextSize(self.text or "type here", FONT, self.size, 2)
        half = np.array([w / 2 + 14, h / 2 + 14])
        return self.pos - half, self.pos + half

    def move(self, delta):
        self.pos = self.pos + delta

    def scale(self, factor):
        self.size = float(np.clip(self.size * factor, 0.4, 4.0))

    def draw(self, img, pan, editing=False):
        lo, hi = (b + pan for b in self.bounds())
        cv2.rectangle(img, lo.astype(int), hi.astype(int), (0, 255, 255) if editing else (200, 200, 200), 2)
        text = self.text + ("|" if editing else "") or "type here"
        cv2.putText(img, text, (int(lo[0]) + 14, int(hi[1]) - 14), FONT, self.size,
                    self.colour, 2, cv2.LINE_AA)


class Hold:
    """Becomes True once, after the same target is held long enough."""

    def __init__(self, grace=0.0):
        self.key, self.start, self.done, self.progress = None, 0, False, 0.0
        self.grace, self.seen = grace, 0  # ignore tracking drop-outs this short

    def update(self, key, now, seconds):
        if key is None and self.key is not None and now - self.seen < self.grace:
            return False
        self.seen = now
        if key != self.key:
            self.key, self.start, self.done = key, now, False
        self.progress = 0.0 if key is None or self.done else min((now - self.start) / seconds, 1.0)
        if self.progress >= 1.0:
            self.done = True
            return True
        return False


class App:
    def __init__(self, width, height):
        self.w, self.h = width, height
        self.items = []
        self.pan = np.zeros(2)
        self.colour = COLOURS[0]
        self.stroke_owner = None  # drawing currently being drawn
        self.grab = None
        self.pan_last = None
        self.rotating = None
        self.menu = None  # None or "shape"
        self.shape_target = None
        self.editing = None
        self.holds = {k: Hold() for k in ("select", "three_d", "t", "thumb", "quick", "erase", "remove")}
        self.holds["select"], self.holds["quick"] = Hold(0.35), Hold(0.35)
        self.stretching = self.pull = None
        self.eraser = None
        self.hint, self.hint_until = "", 0
        self.ring = None

    # ---------- helpers ----------
    def say(self, text, now):
        self.hint, self.hint_until = text, now + 2.5

    def item_at(self, screen_point, kinds=(Drawing, TextBox)):
        p = screen_point - self.pan
        for item in reversed(self.items):
            if isinstance(item, kinds):
                lo, hi = item.bounds()
                if np.all(p >= lo - 30) and np.all(p <= hi + 30):
                    return item
        return None

    def stop_actions(self):
        self.stroke_owner = self.grab = self.pan_last = self.rotating = None
        self.stretching = self.pull = None

    def colour_bar(self):
        """(colour, x, y, size) swatches down the right edge."""
        step = min(62, (self.h - 20) // len(COLOURS))
        size = step - 8
        top = (self.h - step * len(COLOURS)) // 2
        return [(c, self.w - size - 70, top + i * step, size) for i, c in enumerate(COLOURS)]

    def quick_colour(self, tip, now):
        """True while the finger is on the colour bar."""
        hit = next((i for i, (_, x, y, s) in enumerate(self.colour_bar())
                    if x - 8 <= tip[0] <= x + s + 8 and y - 4 <= tip[1] <= y + s + 4), None)
        if self.holds["quick"].update(hit, now, QUICK_SECONDS):
            self.colour = COLOURS[hit]
            if self.editing:
                self.editing.colour = self.colour
        bar = self.colour_bar()
        near = tip[0] >= bar[0][1] - 35 and bar[0][2] - 20 <= tip[1] <= bar[-1][2] + bar[-1][3] + 20
        if hit is None:
            if near:
                self.stop_actions()
            return near
        self.stop_actions()
        self.ring = (tip, self.holds["quick"].progress)
        return True

    def erase(self, centre, now):
        """Rubs out 2D lines. 3D shapes and text need a longer hold."""
        self.stop_actions()
        self.eraser = centre
        if not self.holds["erase"].done and not self.holds["erase"].update("e", now, 0.5):
            return
        p = centre - self.pan
        solid = self.item_at(centre)
        if solid is not None and isinstance(solid, Drawing) and not solid.kind:
            solid = None
        if self.holds["remove"].update(solid, now, 1.5):
            self.items.remove(solid)
            if solid is self.editing:
                self.editing = None
        for item in list(self.items):
            if not isinstance(item, Drawing) or item.kind:
                continue
            kept = []
            for stroke in item.strokes:
                dense = [stroke[0]]
                for a, b in zip(stroke, stroke[1:]):
                    n = int(np.linalg.norm(b - a) // 5) + 1
                    dense += [a + (b - a) * k / n for k in range(1, n + 1)]
                if all(np.linalg.norm(q - p) > ERASER for q in dense):
                    kept.append(stroke)
                    continue
                piece = []
                for q in dense + [None]:
                    if q is not None and np.linalg.norm(q - p) > ERASER:
                        piece.append(q)
                        continue
                    if len(piece) > 1:
                        kept.append(piece)
                    piece = []
            item.strokes = kept
            if not kept:
                self.items.remove(item)

    def finish_editing(self):
        if self.editing and not self.editing.text.strip() and self.editing in self.items:
            self.items.remove(self.editing)
        self.editing = None

    def menu_boxes(self):
        """(value, x, y, width, height) for every button now on screen."""
        if self.menu == "shape":  # every 3D shape, best matches first
            best = shapes.CHOICES.get(shapes.recognise(self.shape_target.strokes), [])
            every = [n for group in shapes.CHOICES.values() for n in group]
            names = best + [n for n in every if n not in best]
            cols = max((self.w - 150) // 150, 1)
            return [(n, 20 + (i % cols) * 150, 20 + (i // cols) * 70, 140, 60)
                    for i, n in enumerate(names)]
        if self.editing:  # colour options right above the text box
            lo, _ = self.editing.bounds()
            x = int(np.clip(lo[0] + self.pan[0], 0, max(self.w - 150 - len(COLOURS) * 46, 0)))
            y = int(np.clip(lo[1] + self.pan[1] - 52, 0, self.h - 42))
            return [(c, x + i * 46, y, 42, 42) for i, c in enumerate(COLOURS)]
        return []

    # ---------- one frame ----------
    def update(self, hands, now):
        """hands: {'left': 21x2 array, 'right': 21x2 array} (either may be missing)."""
        self.ring = self.eraser = None
        if len(hands) < 2:
            for k in ("quick", "erase", "remove"):
                self.holds[k].update(None, now, 1)
            self.one_hand(hands, now)
            return
        left, right = hands["left"], hands["right"]
        lp, rp = g.pose(left), g.pose(right)

        # T sign -> new text box
        t_now = g.is_t_sign(left, right)
        if self.holds["t"].update("t" if t_now else None, now, 1.0):
            self.finish_editing()
            self.menu = None
            box = TextBox(np.array([self.w / 2, self.h / 2]) - self.pan, self.colour)
            self.items.append(box)
            self.editing = box
            self.say("Type on keyboard, press Enter when done", now)
        if t_now:
            self.stop_actions()
            return
        if self.check_thumbs(hands, now):
            self.stop_actions()
            return

        tip = right[g.INDEX_TIP]
        if self.pinch(left, right, lp, rp, now):
            return
        erasing = lp == "fist" and rp == "fist" and not self.menu
        if rp == "fist" or (lp == "fist" and rp == "peace"):
            self.menu = None  # right fist closes an open menu
        if erasing:
            self.erase(right[g.MIDDLE_MCP], now)
            return
        self.holds["erase"].update(None, now, 1)
        self.holds["remove"].update(None, now, 1)

        # colour bar: hold the right index finger on a colour
        if rp == "one" and self.quick_colour(tip, now):
            return
        if rp != "one":
            self.holds["quick"].update(None, now, 1)

        # both hands peace -> move the whole canvas
        if lp == "peace" and rp == "peace":
            mid = (left[g.INDEX_TIP] + right[g.INDEX_TIP]) / 2
            last = self.pan_last
            self.stop_actions()
            if last is not None:
                self.pan = self.pan + (mid - last)
            self.pan_last = mid
            return
        self.pan_last = None

        # buttons: hold the right index finger on one for 3 seconds
        boxes = self.menu_boxes()
        if boxes and rp == "one":
            hit = next((i for i, (_, x, y, w, h) in enumerate(boxes)
                        if x <= tip[0] <= x + w and y <= tip[1] <= y + h), None)
            if self.menu or hit is not None:
                self.stop_actions()
                if self.holds["select"].update(hit, now, HOLD_SECONDS if self.menu else QUICK_SECONDS):
                    self.choose(boxes[hit][0], now)
                self.ring = (tip, self.holds["select"].progress)
                return
        self.holds["select"].update(None, now, 1)

        # left fist + right peace -> move / resize one thing
        if lp == "fist" and rp == "peace":
            self.move_resize(right)
            return
        self.grab = None

        # right open palm -> turn 3D, then rotate
        if rp == "open":
            self.palm(right, now)
            return
        self.rotating = None
        self.holds["three_d"].update(None, now, 1)

        if lp == "open" and rp == "one" and not self.menu:
            self.draw_point(tip - self.pan)
        else:
            self.stroke_owner = None

    def one_hand(self, hands, now):
        """Only one hand on screen: no drawing or moving. Thumbs up still edits text."""
        self.stop_actions()
        for k in ("select", "three_d", "t"):
            self.holds[k].update(None, now, 1)
        if not hands:
            self.holds["thumb"].update(None, now, 1)
            return
        self.check_thumbs(hands, now)

    def check_thumbs(self, hands, now):
        target = None
        for p in hands.values():
            if g.pose(p) == "thumbs_up":
                target = target or self.item_at(p[g.THUMB_TIP], (TextBox,))
        if self.holds["thumb"].update(target, now, 1.0):
            self.finish_editing()
            self.editing, self.menu = target, None
            self.say("Editing - press Enter when done", now)
        return target is not None

    def choose(self, value, now):
        if self.menu == "shape":
            d = self.shape_target
            d.to_3d(value)
            self.say("Move open palm to rotate, fist to stop", now)
        else:
            if self.editing:
                self.editing.colour = value
            else:
                self.colour = value
        self.menu = None

    def draw_point(self, p):
        if self.stroke_owner is None:
            # a stroke starting on/near the last drawing joins it (e.g. cube edges)
            near = self.item_at(p + self.pan, (Drawing,))
            if near is None or near.kind or near.colour != self.colour:
                near = Drawing(self.colour)
                self.items.append(near)
            near.strokes.append([p.copy()])
            self.stroke_owner = near
            return
        stroke = self.stroke_owner.strokes[-1]
        smooth = stroke[-1] * 0.4 + p * 0.6
        if np.linalg.norm(smooth - stroke[-1]) > 3:
            stroke.append(smooth)

    def move_resize(self, right):
        self.stroke_owner = self.rotating = None
        a, b = right[g.INDEX_TIP], right[g.MIDDLE_TIP]
        mid = (a + b) / 2
        spread = g.dist(a, b) / g.hand_size(right)
        if self.grab is None:
            item = self.item_at(mid)
            if item is not None:
                self.grab = [item, mid, spread]
            return
        item, last_mid, last_spread = self.grab
        item.move(mid - last_mid)
        self.grab[1] = mid
        change = spread - last_spread
        if abs(change) > 0.06:  # ignore small shakes
            item.scale(float(np.clip(1 + change * 0.8, 0.85, 1.15)))
            self.grab[2] = spread

    def pinch(self, left, right, lp, rp, now):
        """Both hands pinching stretches. Right pinch alone pulls 2D into 3D."""
        limit = 0.45 if self.stretching else 0.3  # easier to keep than to start
        both = g.is_pinch(left, limit) and g.is_pinch(right, limit)
        a, b = g.pinch_point(left), g.pinch_point(right)
        if both:
            if self.stretching is None:
                item = self.item_at(a, (Drawing,))
                self.stop_actions()
                self.menu = None
                if item is None:
                    return True
                lo, hi = item.bounds()
                gap = b - a
                # which way the right hand pulls; level hands: upwards = taller
                sign = np.array([1.0 if gap[0] >= 0 else -1.0, 1.0 if gap[1] > 60 else -1.0])
                axes = None
                if item.kind:  # the shape's own axis that faces sideways / upright
                    rot = np.abs(shapes.rotation(item.rx, item.ry))
                    across = int(np.argmax(rot[0]))
                    upright = max((i for i in range(3) if i != across), key=lambda i: rot[1, i])
                    axes = (across, upright)
                self.stretching = dict(item=item, start=b, sign=sign, lo=lo, hi=hi, axes=axes,
                                       strokes=[[p.copy() for p in s] for s in item.strokes],
                                       dims=item.dims.copy(),
                                       centre=None if item.centre is None else item.centre.copy())
            self.stretch(b)
            return True
        self.stretching = None
        if rp != "pinch":
            self.pull = None
            return False
        self.stroke_owner = self.grab = self.rotating = self.pan_last = None
        if self.pull is None:
            self.pull = (self.item_at(b, (Drawing,)), b)
        item, start = self.pull
        if item is not None and not item.kind and g.dist(start, b) > 80:
            found = shapes.recognise(item.strokes)
            if found:
                item.to_3d(shapes.CHOICES[found][0])
                self.menu = None
                self.say("Now 3D: " + item.kind, now)
            else:
                self.say("Close the shape, or use your palm for 3D", now)
            self.pull = (None, start)
        return True

    def stretch(self, b):
        st = self.stretching
        item, lo, hi, sign = st["item"], st["lo"], st["hi"], st["sign"]
        size = np.maximum(hi - lo, 1)
        factor = np.clip((size + sign * (b - st["start"])) / size,
                         30 / size, np.maximum(900 / size, 1))
        if item.kind:
            dims = st["dims"].copy()
            for screen, axis in enumerate(st["axes"]):
                dims[axis] = np.clip(dims[axis] * factor[screen], 0.2, 5)
            item.dims = dims
            new_lo, new_hi = item.bounds()
            old = (lo + hi) / 2
            # keep the side held by the left hand where it was
            wanted = old + sign * ((new_hi - new_lo) - size) / 2
            item.centre = item.centre + wanted - (new_lo + new_hi) / 2
        else:
            anchor = np.where(sign > 0, lo, hi)
            item.strokes = [[anchor + (p - anchor) * factor for p in s] for s in st["strokes"]]

    def palm(self, right, now):
        self.stroke_owner = None
        centre = right[g.MIDDLE_MCP]
        if self.rotating:
            item, last = self.rotating
            delta = centre - last
            item.ry += delta[0] * 0.012
            item.rx -= delta[1] * 0.012
            self.rotating = [item, centre.copy()]
            return
        if self.menu == "shape":
            return
        target = self.item_at(centre, (Drawing,))
        if target is not None and target.kind:
            self.rotating = [target, centre.copy()]
            return
        if self.holds["three_d"].update(target, now, HOLD_SECONDS):
            self.menu, self.shape_target = "shape", target
            self.say("Hold 1 finger on a 3D option", now)
        self.ring = (centre, self.holds["three_d"].progress)

    # ---------- keyboard ----------
    def key(self, k):
        """Returns False when the app should close."""
        if k < 0 or k == 255:
            return True
        if self.editing:
            if k in (13, 10, 27):
                self.finish_editing()
            elif k in (8, 127):
                self.editing.text = self.editing.text[:-1]
            elif 32 <= k < 127:
                self.editing.text += chr(k)
            return True
        if k in (ord("q"), 27):
            return False
        if k == ord("c"):
            self.items, self.menu, self.pan = [], None, np.zeros(2)
            self.stop_actions()
        elif k == ord("z") and self.items:
            self.items.pop()
            self.menu = None
            self.stop_actions()
        elif k == ord("t"):  # backup if the T sign is not detected
            box = TextBox(np.array([self.w / 2, self.h / 2]) - self.pan, self.colour)
            self.items.append(box)
            self.editing = box
        return True

    # ---------- screen ----------
    def render(self, img, now):
        for item in self.items:
            if isinstance(item, TextBox):
                item.draw(img, self.pan, item is self.editing)
            else:
                item.draw(img, self.pan)
        for value, x, y, w, h in self.menu_boxes():
            fill = (60, 60, 60) if isinstance(value, str) else value
            cv2.rectangle(img, (x, y), (x + w, y + h), fill, -1)
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 255, 255), 2)
            if isinstance(value, str):
                cv2.putText(img, value, (x + 10, y + 38), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        if self.ring and self.ring[1] > 0:
            centre = tuple(int(v) for v in self.ring[0])
            cv2.ellipse(img, centre, (24, 24), -90, 0, 360 * self.ring[1], (0, 255, 255), 4)
        for colour, x, y, s in self.colour_bar():
            chosen = colour == self.colour
            cv2.rectangle(img, (x, y), (x + s, y + s), colour, -1)
            cv2.rectangle(img, (x, y), (x + s, y + s),
                          (0, 255, 255) if chosen else (255, 255, 255), 5 if chosen else 1)
        if self.eraser is not None:
            cv2.circle(img, tuple(int(v) for v in self.eraser), ERASER, (255, 255, 255), 2)
        if now < self.hint_until:
            cv2.putText(img, self.hint, (20, self.h - 20), FONT, 0.7, (0, 255, 255), 2, cv2.LINE_AA)



# ===================== ORIGINAL + CURVE (added later) =====================
Drawing.curve = 0.0
Drawing.outline = None
App.still = None
App.edit_target = None


def _bounds(self):
    if self.kind:
        lo, hi = shapes.extent(self.kind, self.rx, self.ry, self.dims, self.curve, self.outline)
        return self.centre + lo * self.radius, self.centre + hi * self.radius
    pts = np.array([p for s in self.strokes for p in s])
    return pts.min(0), pts.max(0)


def _to_3d(self, kind, outline=None):
    lo, hi = self.bounds()
    self.centre, self.radius = (lo + hi) / 2, max(hi - lo) / 2
    self.kind, self.curve = kind, 0.0
    if kind == "original":
        self.outline = (outline - self.centre) / self.radius
        self.rx, self.ry = -0.35, 0.45  # a slight turn so the depth shows


def _draw(self, img, pan):
    if self.kind:
        shapes.render(img, self.kind, self.centre + pan, self.radius, self.rx, self.ry,
                      self.colour, self.dims, self.curve, self.outline)
        return
    for s in self.strokes:
        pts = (np.array(s) + pan).astype(np.int32)
        cv2.polylines(img, [pts], False, self.colour, 5, cv2.LINE_AA)


Drawing.bounds, Drawing.to_3d, Drawing.draw = _bounds, _to_3d, _draw


def _slider_rect(self):
    return 40, self.w - 220, 60  # left x, right x, y of the curve bar


App.slider_rect = _slider_rect

_old_update, _old_palm, _old_choose = App.update, App.palm, App.choose
_old_boxes, _old_render = App.menu_boxes, App.render


def _update(self, hands, now):
    if self.menu == "edit" and self.edit_target not in self.items:
        self.menu = None
    before = self.colour
    if self.menu == "edit" and len(hands) == 2:
        tip = hands["right"][g.INDEX_TIP]
        x0, x1, y = self.slider_rect()
        if g.pose(hands["right"]) == "one" and x0 - 30 <= tip[0] <= x1 + 30 and abs(tip[1] - y) < 45:
            self.ring = self.eraser = None
            self.stop_actions()
            self.edit_target.curve = float(np.clip((tip[0] - x0) / (x1 - x0), 0, 1))
            return
    _old_update(self, hands, now)
    if self.menu == "edit" and self.colour != before:
        self.edit_target.colour = self.colour  # colour bar recolours the shape
    if not (len(hands) == 2 and g.pose(hands["right"]) == "open"):
        self.still = None


def _palm(self, right, now):
    centre = right[g.MIDDLE_MCP]
    if self.still is None or g.dist(self.still[0], centre) > 30:
        self.still = (centre.copy(), now)
    _old_palm(self, right, now)
    if self.rotating and self.menu != "edit":  # palm held still on a 3D shape
        t = now - self.still[1]
        if t > 0.8:
            self.ring = (centre, min((t - 0.8) / (HOLD_SECONDS - 0.8), 1.0))
        if t >= HOLD_SECONDS:
            self.menu, self.edit_target = "edit", self.rotating[0]
            self.say("Drag 1 finger on the top bar to curve. Right fist = done", now)


def _choose(self, value, now):
    if self.menu != "shape":
        return _old_choose(self, value, now)
    d = self.shape_target
    if value == "original":
        pts = shapes.outline(d.strokes)
        if pts is None:
            self.menu = None
            self.say("Close the shape first, so it can be filled in", now)
            return
        d.to_3d("original", pts)
    else:
        d.to_3d(value)
    if d.kind in shapes.CURVABLE:
        self.menu, self.edit_target = "edit", d
        self.say("Drag 1 finger on the top bar to curve. Right fist = done", now)
    else:
        self.menu = None
        self.say("Already round. Move open palm to rotate", now)


def _menu_boxes(self):
    boxes = _old_boxes(self)
    if self.menu != "shape":
        return boxes
    names = ["original"] + [b[0] for b in boxes]
    cols = max((self.w - 150) // 150, 1)
    return [(n, 20 + (i % cols) * 150, 20 + (i // cols) * 70, 140, 60) for i, n in enumerate(names)]


def _render(self, img, now):
    _old_render(self, img, now)
    if self.menu == "edit" and self.edit_target is not None:
        x0, x1, y = self.slider_rect()
        c = self.edit_target.curve
        knob = int(x0 + (x1 - x0) * c)
        cv2.line(img, (x0, y), (x1, y), (90, 90, 90), 12, cv2.LINE_AA)
        cv2.line(img, (x0, y), (knob, y), (0, 255, 255), 12, cv2.LINE_AA)
        cv2.circle(img, (knob, y), 20, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(img, f"Curve {int(c * 100)}%", (x0, y - 28), FONT, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, "drag 1 finger on bar | colours on right | right fist = done",
                    (x0, y + 48), FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)


App.update, App.palm, App.choose = _update, _palm, _choose
App.menu_boxes, App.render = _menu_boxes, _render