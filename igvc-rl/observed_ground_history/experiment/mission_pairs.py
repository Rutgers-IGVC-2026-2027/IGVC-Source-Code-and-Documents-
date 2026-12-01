"""Only two labelled GPS pairs cross the judge/controller boundary.

Member order is canonical coordinate order, never traversal order. This module
contains no course map, target severity, route, or endpoint entrance/exit label.
"""
import math
import json

LABELS=('endpoints','inner')
POINT_KEYS={'latitude_deg','longitude_deg'}
def canonical_pairs(value):
    if not isinstance(value,dict) or set(value)!=set(LABELS):raise ValueError('mission needs only endpoints and inner GPS pairs')
    result={};seen=[]
    for label in LABELS:
        pair=value[label]
        if not isinstance(pair,(list,tuple)) or len(pair)!=2:raise ValueError('each labelled pair needs exactly two points')
        points=[]
        for point in pair:
            if not isinstance(point,dict) or set(point)!=POINT_KEYS:raise ValueError('GPS point may contain latitude_deg and longitude_deg only')
            if any(isinstance(v,bool) or not isinstance(v,(int,float)) for v in point.values()):raise ValueError('GPS coordinates must be JSON numbers')
            lat,lon=float(point['latitude_deg']),float(point['longitude_deg'])
            if not all(map(math.isfinite,(lat,lon))) or not -90<=lat<=90 or not -180<=lon<=180:raise ValueError('invalid GPS coordinate')
            points.append((lat,lon));seen.append((lat,lon))
        result[label]=[dict(latitude_deg=a,longitude_deg=b) for a,b in sorted(points)]
    if len(set(seen))!=4:raise ValueError('the four GPS positions must be distinct')
    return result

def canonical_origin(pairs):
    pairs=canonical_pairs(pairs)
    return min((p['latitude_deg'],p['longitude_deg']) for label in LABELS for p in pairs[label])

def load_pairs(text):
    """Parse JSON strictly, rejecting duplicate keys and nonstandard constants."""
    def unique(items):
        value={}
        for key,item in items:
            if key in value:raise ValueError('duplicate JSON key')
            value[key]=item
        return value
    def invalid_constant(value):raise ValueError('nonfinite JSON constant')
    return canonical_pairs(json.loads(text,object_pairs_hook=unique,parse_constant=invalid_constant))
