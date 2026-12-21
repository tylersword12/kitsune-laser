"""Undo / redo via whole-document snapshots (cheap: images are shared by reference, not copied)."""
from __future__ import annotations

import copy


class History:
    def __init__(self, limit: int = 200):
        self.limit = limit
        self.stack: list[dict] = []
        self.index = -1
        self.restoring = False

    def reset(self, state: dict):
        self.stack = [state]
        self.index = 0

    def push(self, state: dict) -> bool:
        if self.restoring:
            return False
        if 0 <= self.index < len(self.stack) and _same(self.stack[self.index], state):
            return False
        del self.stack[self.index + 1:]
        self.stack.append(state)
        if len(self.stack) > self.limit:
            self.stack.pop(0)
        self.index = len(self.stack) - 1
        return True

    @property
    def can_undo(self):
        return self.index > 0

    @property
    def can_redo(self):
        return self.index < len(self.stack) - 1

    def undo(self):
        if not self.can_undo:
            return None
        self.index -= 1
        return copy.copy(self.stack[self.index])

    def redo(self):
        if not self.can_redo:
            return None
        self.index += 1
        return copy.copy(self.stack[self.index])


def _same(a: dict, b: dict) -> bool:
    if a.get("layers") != b.get("layers") or len(a["items"]) != len(b["items"]):
        return False
    for x, y in zip(a["items"], b["items"]):
        if x.keys() != y.keys():
            return False
        for k in x:
            if k == "gray":
                if x[k] is not y[k]:
                    return False
            elif x[k] != y[k]:
                return False
    return True
