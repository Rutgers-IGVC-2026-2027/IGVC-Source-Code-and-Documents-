"""Evaluator-side captured parking-lot sky and scanned asphalt; sensor inputs unchanged."""
import math,shutil
from pathlib import Path
from xml.etree import ElementTree as ET
from competition_field import render as base

def render(truth,seed,output):
    path=Path(output)
    for name in ('parking-dome.obj','parking-horizon.jpg','asphalt-plane.obj','asphalt-albedo.jpg'):
        shutil.copy2(Path(__file__).with_name(name),path/name)
    def uri(name):return (path/name).resolve().as_uri()
    tree=ET.fromstring(base(truth,seed,output),parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    world=tree.find('world')
    tree_model=world.find("model[@name='trees']")
    world.remove(tree_model)
    g=world.find("model[@name='ground']/link/visual[@name='asphalt']")
    geo=g.find('geometry');geo.clear()
    ET.SubElement(ET.SubElement(geo,'mesh'),'uri').text=uri('asphalt-plane.obj')
    g.find('material/pbr/metal/albedo_map').text=uri('asphalt-albedo.jpg')
    dome=ET.SubElement(world,'model',name='photo_surrounds')
    ET.SubElement(dome,'static').text='true'
    ET.SubElement(dome,'pose').text=f"13 {11*truth['handedness']} 0 0 0 {math.radians(seed%360):.8f}"
    link=ET.SubElement(dome,'link',name='horizon')
    visual=ET.SubElement(link,'visual',name='sky')
    ET.SubElement(visual,'cast_shadows').text='false'
    mesh=ET.SubElement(ET.SubElement(visual,'geometry'),'mesh')
    ET.SubElement(mesh,'uri').text=uri('parking-dome.obj');ET.SubElement(mesh,'scale').text='68 68 68'
    material=ET.SubElement(visual,'material');ET.SubElement(material,'lighting').text='false'
    ET.SubElement(material,'ambient').text='1 1 1 1';ET.SubElement(material,'diffuse').text='1 1 1 1'
    pbr=ET.SubElement(ET.SubElement(material,'pbr'),'metal')
    ET.SubElement(pbr,'albedo_map').text=uri('parking-horizon.jpg')
    ET.SubElement(pbr,'roughness').text='1';ET.SubElement(pbr,'metalness').text='0'
    return ET.tostring(tree,encoding='unicode')
