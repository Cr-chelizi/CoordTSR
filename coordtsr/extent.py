"""Prompt edits for the published validation templates."""
import re


def flip(s,mapping):
 return re.sub(r'\b(?:'+ '|'.join(mapping) +r')\b',lambda m:mapping[m[0]],s,flags=0)

def transform(ds,t):
 if ds not in {"qata", "busi", "kvasir"}:
  raise ValueError("Expected qata, busi or kvasir")
 s=t.lower().strip().rstrip('.')
 if ds=='qata':
  m=re.fullmatch(r'(unilateral|bilateral) pulmonary infection,\s*(.+?),\s*(.+)',s)
  if m is None:
   raise ValueError("Description does not match the dataset template")
  side,count,loc=m.groups()
  if side=='bilateral':
   # Deterministic collapse to the reflected first region, not an image- or mask-based selection.
   newloc=flip(loc.split(' and ')[0],{'left':'right','right':'left','upper':'lower','lower':'upper'})
   wrong=f'Unilateral pulmonary infection, one infected area, {newloc}.'
  else:
   newloc=flip(loc,{'left':'right','right':'left','upper':'lower','lower':'upper'})
   wrong=f'Bilateral pulmonary infection, two infected areas, {newloc} and {loc}.'
  return f'{side}, {count}, {loc}.'.capitalize(),'Pulmonary infection.',wrong,True
 if ds=='busi' and s.startswith('no tumor'):
  # Disease absence is not a size/count cue. Same negative prompt in all arms.
  return t,t,t,False
 if ds=='busi':
  m=re.fullmatch(r'(one|two|three) (small|medium|large) (.+?) tumors? at the (.+?) in the breast ultrasound image',s)
  if m is None:
   raise ValueError("Description does not match the dataset template")
  count,size,phenotype,loc=m.groups()
 else:
  m=re.fullmatch(r'(one|two|three) (small|medium|large) (.+?) polyps?, located in (.+?) of the image',s)
  if m is None:
   raise ValueError("Description does not match the dataset template")
  count,size,phenotype,loc=m.groups()
 # Kvasir occasionally repeats a size adjective in the phenotype slot.
 rest=' '.join(re.sub(r'\b(?:small|medium|large|one|two|three|multiple)\b','',phenotype).split())
 other=flip(loc,{'left':'right','right':'left','top':'bottom','bottom':'top','center':'left','central':'left','upper':'lower','lower':'upper','middle':'right'})
 ns={'small':'large','large':'small','medium':'large'}[size]
 nc='two' if count=='one' else 'one'
 if ds=='busi':
  wrong=f'{nc} {ns} {rest} '+('tumors' if nc=='two' else 'tumor')+f' at the {other} in the breast ultrasound image.'
  stripped=f'{rest} tumor in the breast ultrasound image.'
 else:
  wrong=f'{nc} {ns} {rest} '+('polyps' if nc=='two' else 'polyp')+f', located in {other} of the image.'
  stripped=f'{rest} polyp.'
 extra=' '.join(re.findall(r'\b(?:small|medium|large)\b',phenotype))
 return f'{count} {size} {extra} at {loc}.'.replace('  ',' ').capitalize(),stripped.capitalize(),wrong.capitalize(),True
