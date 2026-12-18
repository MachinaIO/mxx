#!/usr/bin/env python3
"""Lift helper columns while keeping each column's source error existential local.

The decoded fresh error is independent of the source error. Thus the row/object
assembly needs a uniform source bound, not one source error shared by all columns.
Usage: gen_lh_helper_local_assembly.py <package dir>
"""
import re,sys
from pathlib import Path
from lh_stmt import binders,named
p=Path(sys.argv[1])
modules=[('LHDecRowRun103','LHHelperRowLocal','decrow_run_103','helper_row_local'),
 ('LHRefreshedObjectRun103','LHHelperObjectLocal','refreshed_object_run_103','helper_object_local'),
 ('LHRefreshStepObjectRun103','LHHelperStepLocal','refreshed_step_run_103','helper_step_local')]
for idx,(src,dst,thm,newthm) in enumerate(modules):
 s=(p/f'proof/{src}.lean').read_text();a=s.index('theorem ');b=s.index(' := by',a)
 bs,concl=binders(s[a:b]);newbs=[]
 for kind,bd in bs:
  ns,ty=named(bd)
  if ns[0]=='hex':continue
  if 'ex' in ns:ns.remove('ex')
  if ns[0]=='dt_hs_hc₁':
   left,right=ty.split(', ∀ (jp : Nat)',1)
   ty=left+', ∃ ex : ErrorMatrix 8 1 25, CoeffBound ex Bex ∧ ∀ (jp : Nat)'+right
   # Outer component indexing no longer applies to this column-local error.
   ty=re.sub(r'\(ex ⟨jk, hb_jk⟩\)', 'ex',ty)
  newbs.append(kind+' '.join(ns)+' : '+ty+(')' if kind=='(' else '}'))
 body=s[b+len(' := by'):s.rindex('\nend Stage_evaluate')]
 if idx==0:
  target='  have h := deccol_run_103'
  body=body.replace(target,'  obtain ⟨ex, hex, hsource⟩ := dt_hs_hc₁ j j.isLt cw hb\n'+target)
  body=body.replace('(dt_hs_hc₁ j j.isLt cw hb)','hsource')
 elif idx==1:
  body=body.replace('decrow_run_103','helper_row_local').replace(' (ex := ex k)','').replace(' (hex k k.isLt cw hb)','')
 else:
  body=body.replace('refreshed_object_run_103','helper_object_local').replace(' (hex w1 hb1)','')
 header=s[:a]
 # Import the original assembly to retain its error and component definitions.
 header=f'import {src}\n'+(f'import {modules[idx-1][1]}\n' if idx else '')+header
 header=header.replace('/-- The actual-run CRT row', '/-- The helper CRT row with a column-local source error')
 text=header+'theorem '+newthm+'\n    '+'\n    '.join(newbs)+' :\n    '+concl+' := by'+body+'\nend Stage_evaluate\n'
 # Replace generated module attribution and document the new quantifier scope.
 text=text.replace('`generator/gen_lh_decrow_run.py`','`generator/gen_lh_helper_local_assembly.py`').replace('`generator/gen_lh_refobject_run.py`','`generator/gen_lh_helper_local_assembly.py`').replace('`generator/gen_lh_refstep_run.py`','`generator/gen_lh_helper_local_assembly.py`')
 (p/f'proof/{dst}.lean').write_text(text)
 print('Emitted '+dst)
