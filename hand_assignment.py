"""
Assigns each tracked hand to the nearest tracked body.

Strategy:
  1. For each hand, compute the distance from the hand's center to every
     body's left_wrist and right_wrist pose landmark.
  2. Assign the hand to the body whose wrist point is closest, provided
     the distance is within HAND_BODY_MAX_ASSIGN_DISTANCE_PX.
  3. Each body can be assigned at most one "Left" and one "Right" hand
     (prevents a single body from claiming all hands when a second person
     has hands close to it).
  4. Hands that cannot be matched to any body are assigned body_id=None
     and body_side=None.

Output: each hand dict gets two new keys:
    "body_id"   : int | None   — the body's stable ID
    "body_side" : "Left" | "Right" | None  — which arm this hand is on
"""

from __future__ import annotations
import math
from config import HAND_BODY_MAX_ASSIGN_DISTANCE_PX


def assign_hands_to_bodies(
    hands: list[dict],
    bodies: list[dict],
) -> list[dict]:
    """
    Mutates each hand dict in-place by adding "body_id" and "body_side".
    Returns the same list.
    """
    # Clear previous assignment
    for hand in hands:
        hand["body_id"]   = None
        hand["body_side"] = None

    if not bodies:
        return hands

    # Build a slot table: body_id -> {"Left": taken?, "Right": taken?}
    slots: dict[int, dict[str, bool]] = {
        body["id"]: {"Left": False, "Right": False}
        for body in bodies
        if "id" in body
    }

    # For each hand, find the best (body, side) candidate
    candidates = []   # (distance, hand_idx, body_id, side)

    for h_idx, hand in enumerate(hands):
        hx, hy = hand["center"]
        hand_type = hand.get("type")   # preferred side

        for body in bodies:
            if "id" not in body:
                continue
            bid = body["id"]

            wrist_points = {
                "Left" : body.get("left_wrist"),
                "Right": body.get("right_wrist"),
            }

            for side, wrist in wrist_points.items():
                if wrist is None:
                    continue
                wx, wy = wrist
                dist = math.hypot(hx - wx, hy - wy)
                if dist > HAND_BODY_MAX_ASSIGN_DISTANCE_PX:
                    continue

                # Penalise if hand's chirality disagrees with the body side
                # (but still allow it — pose detection can be wrong)
                chirality_penalty = 0 if (hand_type is None or hand_type == side) else 40
                candidates.append((dist + chirality_penalty, h_idx, bid, side))

    # Greedy assignment: process closest candidates first
    candidates.sort(key=lambda c: c[0])
    assigned_hands: set[int] = set()

    for dist, h_idx, bid, side in candidates:
        if h_idx in assigned_hands:
            continue
        if slots[bid][side]:
            continue   # slot already taken

        hands[h_idx]["body_id"]   = bid
        hands[h_idx]["body_side"] = side
        # Derive a stable hand ID from body identity so it survives disappear/reappear.
        # Body 0 Left=0, Body 0 Right=1, Body 1 Left=2, Body 1 Right=3, …
        hands[h_idx]["id"] = bid * 2 + (0 if side == "Left" else 1)
        slots[bid][side] = True
        assigned_hands.add(h_idx)

    return hands
