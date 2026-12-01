"""Evaluator-only IGVC drum materials; no geometry/mission/navigation inputs.

Use after the existing photographic field generator and before prepare.build.
The paired appearance RNG never changes or reads obstacle coordinates/gaps.
"""
from pathlib import Path
import argparse,hashlib,json,random,shutil
import xml.etree.ElementTree as ET

PALETTE=('orange','white','brown','green','black')
WEAR=('clean','used','weathered')
ASSETS=Path(__file__).parent

def stage_assets(output,source=ASSETS):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((source/'obstacle_asset_manifest.json').read_text())
    for row in manifest['files']:
        src=source/('obstacle_asset_'+row['file']);dst=output/row['file']
        if hashlib.sha256(src.read_bytes()).hexdigest()!=row['sha256']:raise ValueError('Asset changed: '+str(src))
        if src.resolve()!=dst.resolve():shutil.copy2(src,dst)
    if (source/'obstacle_asset_manifest.json').resolve()!=(output/'manifest.json').resolve():shutil.copy2(source/'obstacle_asset_manifest.json',output/'manifest.json')
    return output

def apply(world_xml,seed,output,*,asset_source=ASSETS,write_report=True,orange_drums=False):
    """Change only existing barrel body/band/rim material and UV-only mesh URI."""
    assets=stage_assets(Path(output)/'obstacle-appearance',Path(asset_source))
    root=ET.fromstring(world_xml,parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    world=root.find('world');models=[]
    for model in world.findall('model'):
        visuals=model.findall('link/visual')
        names={v.get('name') for v in visuals}
        if model.get('name','').startswith('barrel_'):
            if names!={'body','bands','rims'}:raise ValueError('Unexpected photographic barrel visual parts')
            models.append(model)
    if not models:raise ValueError('Expected existing photographic three-part barrel visuals')
    rng=random.Random('igvc-obstacle-material-v1:'+str(seed))
    colors=[PALETTE[i%len(PALETTE)] for i in range(len(models))];rng.shuffle(colors)
    if orange_drums:
        colors = ['orange'] * len(models)
    rows=[]
    for model,color in zip(models,colors):
        wear=rng.choice(WEAR);row=dict(model=model.get('name'),color=color,wear=wear,parts={})
        for visual in model.findall('link/visual'):
            part=visual.get('name');mesh=visual.find('geometry/mesh');original=mesh.findtext('uri')
            if Path(original).name!='drum-'+part+'.obj':raise ValueError('Unexpected drum visual asset: '+original)
            mesh.find('uri').text=(assets/('drum-'+part+'-uv.obj')).resolve().as_uri()
            name=(color+'-'+wear if part=='body' else 'bands-'+wear if part=='bands' else 'rims')+'.png'
            material=visual.find('material');material.clear()
            for tag,value in [('ambient','1 1 1 1'),('diffuse','1 1 1 1'),('specular','.06 .06 .06 1'),('emissive','0 0 0 1')]:ET.SubElement(material,tag).text=value
            metal=ET.SubElement(ET.SubElement(material,'pbr'),'metal')
            ET.SubElement(metal,'albedo_map').text=(assets/name).resolve().as_uri()
            ET.SubElement(metal,'metalness').text='0'
            ET.SubElement(metal,'roughness').text='0.92' if part=='rims' else {'clean':'.43','used':'.55','weathered':'.68'}[wear] if part=='bands' else {'clean':'.72','used':'.84','weathered':'.94'}[wear]
            row['parts'][part]=dict(texture=name,mesh='drum-'+part+'-uv.obj',roughness=metal.findtext('roughness'))
        rows.append(row)
    report=dict(schema='igvc-obstacle-material-v1',appearance_seed=seed,palette=PALETTE,assignment_rule='Balanced shuffled rule-listed colors; independent domain-separated RNG; no coordinate/route/passage input',barrels=rows)
    if orange_drums:
        report['assignment_rule'] = 'Orange traffic drums with white bands; separate colored flank markers.'
    if write_report:(Path(output)/'obstacle-appearance.json').write_text(json.dumps(report,indent=2)+'\n')
    return ET.tostring(root,encoding='unicode'),report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('input',type=Path);p.add_argument('output',type=Path);p.add_argument('--seed',required=True,type=int);a=p.parse_args()
    result,_=apply(a.input.read_text(),a.seed,a.output.parent);a.output.write_text(result)
