"""The doctor's side of the inspection loop: understand a typed reply, and stand-ins for a doctor.

`parse_reply` is keyword based, so it needs no network and gives the same answer every time. It
only decides between five actions; anything it cannot place comes back as 'unclear', and the
robot asks again instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .colon_lesions import FINDINGS, HELD_OUT, NAMES

KIND_WORDS = {
    'bump': r'bumps?|polyps?|raised|lumps?|nodules?|growths?',
    'rough': r'rough\w*|ulcer\w*|textured?|granular|uneven',
    'narrowing': r'narrow\w*|stenosis|strictures?|constrict\w*|tight\w*',
    # Findings the spotter never learned: only a checker such as Qwen can look for them.
    'bleeding': r'bleed\w*|haemorrhag\w*|hemorrhag\w*',
    'mass': r'mass(?:es)?|tumou?rs?|cancer\w*|carcinoma\w*|malignan\w*',
}
NOT_A_FINDING = r'folds?|normal|nothing|healthy|stains?|blood|bubbles?|debris|red spot|discolou?r\w*|artefacts?|artifacts?'
CLOSER = r"closer|zoom|look again|another look|second look|can'?t (?:tell|see)|cannot (?:tell|see)|not sure|unsure|unclear|blurry|dark"
FURTHER = r'back up|back off|move back|further (?:away|back)|too close'
STOP = r'stop|abort|end (?:the|this) (?:exam\w*|inspection|run)|pull (?:it )?out'
YES = r'yes|yeah|yep|correct|right|agreed?|confirm\w*|true|ok(?:ay)?|record it|report it|flag it|note it'
NO = r"no|nope|not|isn'?t|wrong|false|ignore|skip|never|don'?t|without"


@dataclass
class Reply:
    action: str                 # confirm | reject | closer | further | stop | unclear
    kind: str | None = None     # set if the doctor named the lesion
    text: str = ''


def _has(words, text):
    return re.search(rf'\b(?:{words})\b', text) is not None


def _clauses(text):
    t = text.lower().replace('’', "'")
    t = re.sub(r"^\s*(no|nope|yes|yeah|yep)\b[\s,]*", r'\1. ', t)      # "no that is a fold"
    return [c.strip() for c in re.split(r"[.,;:!?]|\bbut\b|\bbecause\b", t) if c.strip()]


def parse_reply(text):
    clauses = _clauses(text)
    whole = ' . '.join(clauses)
    said = [c for c in clauses if not _has(NO, c)]            # clauses that are not a denial
    if any(_has(STOP, c) for c in said):
        return Reply('stop', None, text)
    if _has(r"can'?t (?:tell|see)|cannot (?:tell|see)|not sure", whole) or any(_has(CLOSER, c) for c in said):
        return Reply('closer', None, text)
    if any(_has(FURTHER, c) for c in said):
        return Reply('further', None, text)
    kinds = [k for c in said for k, w in KIND_WORDS.items() if _has(w, c)]
    if kinds:
        return Reply('confirm', kinds[-1], text)
    if any(_has(NOT_A_FINDING, c) for c in said):
        return Reply('reject', None, text)
    if any(_has(NO, c) for c in clauses):
        # "Not normal" and "no, not a stain" deny that it is harmless: too little to act on.
        denied = [c for c in clauses if _has(NO, c)]
        if any(_has(NOT_A_FINDING, c) for c in denied) and not any(
                _has(w, c) for c in denied for w in KIND_WORDS.values()):
            return Reply('unclear', None, text)
        return Reply('reject', None, text)
    if any(_has(YES, c) for c in said):
        return Reply('confirm', None, text)
    return Reply('unclear', None, text)


def parse_instruction(text):
    """What to look for, from the sentence that starts the run. No lesion named = all of them."""
    said = [c for c in _clauses(text or '') if not _has(NO, c)]
    kinds = tuple(k for k in FINDINGS + HELD_OUT if any(_has(KIND_WORDS[k], c) for c in said))
    return kinds or FINDINGS


class SimDoctor:
    """Answers from the simulator's ground truth, in varied wording.

    `unsure`: chance of asking for a closer look the first time a finding is shown."""

    def __init__(self, rng, unsure=0.2, delay=3.0):
        self.rng, self.unsure, self.delay = rng, unsure, delay

    def _say(self, *options):
        return options[self.rng.integers(len(options))]

    def answer(self, question, image, robot_kind, truth, attempt):
        if attempt == 0 and self.rng.random() < self.unsure:
            return self._say("I can't tell from here, move closer.", 'Not sure. Take another look from closer.')
        if truth not in FINDINGS + HELD_OUT:
            what = 'a red stain' if truth == 'decoy' else 'a normal fold'
            return self._say(f"No, that's {what}. Carry on.", f'Ignore it, {what}.')
        if truth == robot_kind:
            return self._say('Yes, record it.', f"Yes, that's a {NAMES[truth]}.", 'Correct.')
        return self._say(f"No, that's a {NAMES[truth]}.", f'Not a {NAMES[robot_kind]}, it is a {NAMES[truth]}.')


class ConsoleDoctor:
    """A person at the keyboard. The picture is saved to `picture` before each question."""

    delay = 0.0

    def __init__(self, picture):
        self.picture = picture

    def answer(self, question, image, robot_kind, truth, attempt):
        import imageio
        imageio.imwrite(self.picture, image)
        return input(f'\n{question}\n(picture: {self.picture})\n> ')
