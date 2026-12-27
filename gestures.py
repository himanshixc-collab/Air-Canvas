"""Turns the 21 hand points from MediaPipe into gesture names."""
import numpy as np

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, MIDDLE_TIP = 0, 4, 5, 8, 9, 12


def dist(a, b):
    return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))


def hand_size(p):
    return dist(p[WRIST], p[MIDDLE_MCP]) + 1e-6


def fingers_up(p):
    """[index, middle, ring, pinky] - True if that finger is straight."""
    return [dist(p[tip], p[WRIST]) > dist(p[tip - 2], p[WRIST]) * 1.15
            for tip in (8, 12, 16, 20)]


def thumb_out(p):
    return dist(p[THUMB_TIP], p[INDEX_MCP]) > hand_size(p) * 0.65


def is_pinch(p, limit=0.3):
    """Thumb tip touching index tip, with the index not folded into the palm."""
    size = hand_size(p)
    return dist(p[THUMB_TIP], p[INDEX_TIP]) < size * limit and dist(p[INDEX_TIP], p[WRIST]) > size * 1.15


def pinch_point(p):
    return (p[THUMB_TIP] + p[INDEX_TIP]) / 2


def pose(p):
    """One of: open, fist, one, peace, pinch, thumbs_up, other."""
    index, middle, ring, pinky = fingers_up(p)
    size = hand_size(p)
    if is_pinch(p):
        return "pinch"
    count = sum((index, middle, ring, pinky))
    if count == 4:
        return "open"
    if count == 0:
        if thumb_out(p) and p[THUMB_TIP][1] < p[INDEX_MCP][1] - size * 0.5:
            return "thumbs_up"
        return "fist"
    if index and count == 1:
        return "one"
    if index and middle and count == 2:
        return "peace"
    return "other"


def is_t_sign(a, b):
    """Two index fingers (or flat hands) making a T."""
    for top, stem in ((a, b), (b, a)):
        if not (fingers_up(top)[0] and fingers_up(stem)[0]):
            continue
        d1 = top[INDEX_TIP] - top[INDEX_MCP]
        d2 = stem[INDEX_TIP] - stem[INDEX_MCP]
        horizontal = abs(d1[0]) > 2 * abs(d1[1])
        vertical = abs(d2[1]) > 2 * abs(d2[0]) and d2[1] < 0
        if not (horizontal and vertical):
            continue
        # the stem's fingertip must touch the middle area of the top bar
        start, end = top[WRIST], top[INDEX_TIP]
        line = end - start
        t = float(np.dot(stem[INDEX_TIP] - start, line) / (np.dot(line, line) + 1e-6))
        if 0.15 < t < 0.95 and dist(stem[INDEX_TIP], start + t * line) < hand_size(top) * 0.6:
            return True
    return False
