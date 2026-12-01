"""Evaluator-only diagram-informed field override; controller receives GPS only."""
from diagram_field import make_field,overview
from diagram_render import render
from scene_light import varied_light

def apply_light(world,truth):
    return varied_light(world,"daylight")
