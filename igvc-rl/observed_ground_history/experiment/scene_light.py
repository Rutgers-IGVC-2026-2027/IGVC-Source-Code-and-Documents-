"""Apply a documented evaluator-only lighting condition to the same course."""
from xml.etree import ElementTree as ET

PROFILES={
    'overcast': {
        'ambient':'.37 .39 .42 1','diffuse':'.25 .28 .33 1',
        'background':'.48 .54 .62 1','direction':'-.25 .33 -.91','cast_shadows':'false'},
    'late_sun': {
        'ambient':'.30 .27 .25 1','diffuse':'.99 .77 .54 1',
        'background':'.69 .66 .61 1','direction':'.87 -.38 -.31','cast_shadows':'true'},
    'low_light': {
        'ambient':'.21 .23 .26 1','diffuse':'.23 .23 .21 1',
        'background':'.39 .43 .49 1','direction':'-.75 .45 -.5','cast_shadows':'true'}
}

def varied_light(world,profile):
    if profile=='daylight':return world
    values=PROFILES[profile]
    parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    xml=ET.fromstring(world,parser)
    scene=xml.find('world/scene')
    sun=xml.find("world/light[@name='sun']")
    for key,value in values.items():
        node=(scene if key in ('ambient','background') else sun).find(key)
        if node is None: raise ValueError(f'Expected world lighting field {key}')
        node.text=value
    return ET.tostring(xml,encoding='unicode')
