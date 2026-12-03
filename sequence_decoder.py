"""Sequence decoder: memorises four jersey numbers and validates their order.

This is a small state machine (new with respect to the practices; it only
uses plain Python). It receives ONE reading per frame (a number or None) and
solves three problems:

    1. Noise      -> a number is accepted only after `confirm_frames`
                     identical consecutive readings (debouncing).
    2. Duplicates -> after accepting a number the decoder is "disarmed" and
                     ignores everything until the reading region has been
                     empty for `release_frames` frames, so a player who stays
                     in front of the camera is counted once.
    3. Order      -> when four numbers are stored they are compared with the
                     configured sequence: equal -> UNLOCKED, else -> ERROR.
"""

from typing import List, Optional, Tuple

from config import SequenceConfig

READING = "READING"      # collecting numbers
UNLOCKED = "UNLOCKED"    # correct sequence: the tracker may run
ERROR = "ERROR"          # wrong sequence: waiting for a reset


class SequenceDecoder:
    """Debounced memory of the last readings with validation and reset."""

    def __init__(self, cfg: SequenceConfig):
        """Store the configuration and start empty."""
        self.cfg = cfg
        self.valid = tuple(cfg.valid_sequence)
        self.reset()

    def reset(self) -> None:
        """Forget everything and start reading again."""
        self.state = READING
        self.sequence: List[int] = []
        self._candidate: Optional[int] = None
        self._count = 0
        self._armed = True        # False = waiting for the player to leave
        self._empty_count = 0
        self._error_time: Optional[float] = None

    @property
    def progress(self) -> Tuple[int, int]:
        """(numbers stored, numbers needed)."""
        return len(self.sequence), len(self.valid)

    @property
    def confirm_ratio(self) -> float:
        """How close the current candidate is to being accepted (0-1)."""
        return min(1.0, self._count / self.cfg.confirm_frames) if self._armed else 0.0

    @property
    def waiting_release(self) -> bool:
        """True while the accepted player has not left the reading region."""
        return not self._armed

    def update(self, number: Optional[int], t: float) -> Optional[int]:
        """Process the reading of one frame.

        Args:
            number: value read in this frame, or None if nothing was read.
            t: frame time in seconds (only used to time the error message).

        Returns:
            The number that has just been accepted, or None.
        """
        if self.state == UNLOCKED:
            return None
        if self.state == ERROR:
            # Automatic reset so the players can simply try again.
            if t - self._error_time >= self.cfg.error_hold_s:
                self.reset()
            return None

        # --- Disarmed: wait until the region is empty long enough ---------
        if not self._armed:
            self._empty_count = self._empty_count + 1 if number is None else 0
            if self._empty_count >= self.cfg.release_frames:
                self._armed = True
                self._candidate, self._count = None, 0
            return None

        # --- Armed: count identical consecutive readings ------------------
        if number is None:
            self._candidate, self._count = None, 0
            return None
        if number == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = number, 1
        if self._count < self.cfg.confirm_frames:
            return None

        # Second protection against duplicates: the same player re-read after
        # a flicker of the detector must not be stored twice.
        if (not self.cfg.allow_repeats) and self.sequence and number == self.sequence[-1]:
            self._armed, self._empty_count = False, 0
            return None

        self.sequence.append(number)
        self._armed, self._empty_count = False, 0
        if len(self.sequence) == len(self.valid):
            if tuple(self.sequence) == self.valid:
                self.state = UNLOCKED
            else:
                self.state = ERROR
                self._error_time = t
        return number
