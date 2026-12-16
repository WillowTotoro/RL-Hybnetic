"""Turn an operator sentence into a tracking cue: which colour to look for, and where.

    "the robot is shining with a green LED"        -> colour=green, region=anywhere
    "red tip, it should be in the left branch"     -> colour=red,   region=left
    "find the dark magnet near the entry"          -> colour=dark,  region=trunk

The language model is used only here, once per sentence, to fill a small fixed
schema. It never sees camera frames and is not in the control loop: the cue seeds
a pixel-level colour search (`ColourCueFinder`) and the per-frame tracking stays
classical (`MagnetBlobTracker`). A keyword parser gives the same schema offline,
so the demo and tests run without network access or credentials.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

# Colours the cue finder can look for. "dark" means an unmarked magnet: any
# foreground blob that is darker than the empty phantom behind it.
COLOURS = ('red', 'green', 'blue', 'yellow', 'dark')

_COLOUR_WORDS = {
    'red': 'red', 'crimson': 'red', 'scarlet': 'red', 'pink': 'red',
    'green': 'green', 'lime': 'green',
    'blue': 'blue', 'cyan': 'blue',
    'yellow': 'yellow', 'amber': 'yellow', 'orange': 'yellow',
    'dark': 'dark', 'black': 'dark', 'grey': 'dark', 'gray': 'dark', 'bare': 'dark',
    'unmarked': 'dark', 'silver': 'dark',
}

# Words that name a part of the phantom. Values are route or tube names; ones the
# current phantom does not have are ignored.
_REGION_WORDS = {
    'entry': 'trunk', 'entrance': 'trunk', 'trunk': 'trunk', 'start': 'trunk',
    'inlet': 'trunk', 'bottom': 'trunk',
    'left': 'left', 'right': 'right', 'middle': 'middle', 'centre': 'middle',
    'center': 'middle',
}

DEFAULT_MODEL = 'claude-opus-5-5'


@dataclass(frozen=True)
class TrackingCue:
    """What to look for and where. `region` is 'anywhere', a route or a tube name."""

    colour: str
    region: str = 'anywhere'
    text: str = ''
    source: str = 'rules'        # 'rules' or 'llm'


def parse_cue_rules(text, regions=()):
    """Keyword parser: first colour word and first region word in the sentence.

    `regions` lists the route and tube names the current phantom has. If no colour
    word is present the cue falls back to 'dark' (look for the unmarked magnet).
    """
    words = re.findall(r'[a-z]+', text.lower())
    colour = next((_COLOUR_WORDS[w] for w in words if w in _COLOUR_WORDS), None)
    if colour is None and re.search(r'\b(led|light|glow|shin)', text.lower()):
        colour = 'green'  # most bench LEDs on hand are green; say the colour to override
    region = 'anywhere'
    for w in words:
        r = _REGION_WORDS.get(w)
        if r is not None and r in regions:
            region = r
            break
    return TrackingCue(colour or 'dark', region, text, 'rules')


def _schema(regions):
    from pydantic import BaseModel, Field

    region_names = tuple(['anywhere', *regions])

    class Cue(BaseModel):
        colour: Literal[COLOURS] = Field(  # type: ignore[valid-type]
            description="Colour of the marker or LED on the robot tip. 'dark' if the "
                        'sentence describes an unmarked magnet or gives no colour.')
        region: Literal[region_names] = Field(  # type: ignore[valid-type]
            description="Part of the tube phantom where the tip should be, or 'anywhere'.")

    return Cue


_SYSTEM = (
    'You turn an operator sentence into a cue for a camera tracker. An overhead '
    'camera looks down on a translucent silicone tube phantom with Y-junctions. A '
    'small magnet on a string (the robot tip) moves inside the tube. The operator '
    'says what the tip looks like and, optionally, where it is. Pick the marker '
    'colour and the region. Region names: "trunk" is the entry tube; "left", '
    '"middle" and "right" are the routes to the three outlets; other names are '
    'individual tube segments. Use "anywhere" unless the sentence says where.')


def parse_cue_llm(text, regions=(), client=None, model=DEFAULT_MODEL):
    """Ask Claude to fill the cue schema. Raises on any API or credential error."""
    import anthropic

    client = client or anthropic.Anthropic()
    # Server-side fallback: if the model declines, the API retries on a substitute.
    response = client.beta.messages.parse(
        model=model,
        max_tokens=1024,
        betas=['server-side-fallback-2026-07-01'],
        fallbacks='default',
        system=_SYSTEM,
        output_config={'effort': 'low'},
        messages=[{'role': 'user', 'content': text}],
        output_format=_schema(tuple(regions)),
    )
    if response.stop_reason == 'refusal' or response.parsed_output is None:
        raise RuntimeError(f'no cue parsed (stop_reason={response.stop_reason})')
    cue = response.parsed_output
    return TrackingCue(cue.colour, cue.region, text, 'llm')


def parse_cue(text, regions=(), use_llm='auto', client=None, model=DEFAULT_MODEL):
    """Sentence -> TrackingCue.

    use_llm: True (Claude, errors propagate), False (keyword rules), or 'auto'
    (Claude when credentials work, keyword rules otherwise).
    """
    if use_llm is False:
        return parse_cue_rules(text, regions)
    try:
        return parse_cue_llm(text, regions, client, model)
    except Exception:
        if use_llm is True:
            raise
        return parse_cue_rules(text, regions)
