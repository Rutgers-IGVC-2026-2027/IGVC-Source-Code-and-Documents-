"""Batch the existing visual-only tape boxes into one mesh for headless GPU rendering."""
import math
import xml.etree.ElementTree as ET
from pathlib import Path

def batch_visuals(world_xml, directory):
    parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True))
    root=ET.fromstring(world_xml,parser=parser)
    link=root.find(".//model[@name='course_paint']/link")
    visuals=link.findall('visual')
    if not visuals: raise ValueError('course paint missing')
    material=visuals[0].find('material')
    material_bytes=ET.tostring(material)
    vertices=[];faces=[]
    for v in visuals:
        if ET.tostring(v.find('material'))!=material_bytes:raise ValueError('tape material differs')
        x,y,z,roll,pitch,yaw=map(float,v.findtext('pose').split())
        if roll or pitch:raise ValueError('expected a ground-painted tape stripe')
        length,width,height=map(float,v.findtext('geometry/box/size').split())
        c,s=math.cos(yaw),math.sin(yaw)
        base=len(vertices)+1
        for sz in (-1,1):
            for sx,sy in ((-1,-1),(1,-1),(1,1),(-1,1)):
                dx,dy=sx*length/2,sy*width/2
                vertices.append((x+c*dx-s*dy,y+s*dx+c*dy,z+sz*height/2))
        for ia,ib,ic,id_ in ((3,2,1,0),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)):
            faces.extend(((base+ia,base+ib,base+ic),(base+ia,base+ic,base+id_)))
        link.remove(v)
    mesh=Path(directory)/'course-tapes.obj'
    with mesh.open('w') as out:
        out.write('o white_course_tapes\ns off\n')
        for vertex in vertices:out.write('v %.7f %.7f %.7f\n'%vertex)
        for face in faces:out.write('f %d %d %d\n'%face)
    visual=ET.SubElement(link,'visual',name='batched_tape')
    geometry=ET.SubElement(visual,'geometry')
    ET.SubElement(ET.SubElement(geometry,'mesh'),'uri').text=mesh.resolve().as_uri()
    visual.append(material)
    return ET.tostring(root,encoding='unicode')
