#!/usr/bin/env python3
"""Close the actual state refresh from the transition LUT and shared sampler row.

Reuse the private refresh's common run/source plumbing, substituting the actual
transition source relation and its independently chosen shared error vector.
Usage: gen_lh_state_refresh_run.py <package dir>
"""
import re,sys
from pathlib import Path
p=Path(sys.argv[1]);s=(p/'proof/LHPrivateRefreshRun.lean').read_text()
s=s.replace('import LHRefreshStepObjectRun97','import LHRefreshStepObjectRun98\nimport LHStateSource')
s=s.replace('gen_lh_private_refresh_run.py','gen_lh_state_refresh_run.py').replace('private-one refresh','state refresh').replace('The actual private-one output','The actual state output').replace('theorem private_refresh_run','theorem state_refresh_run')
s=s.replace('{sm tp newMask : ErrorPoly 8} {zS : Nat}','{sm tp newMask : ErrorPoly 8}')
s=s.replace('cS G sm tp zS 1','cS G sm tp external.input_24.toNat 1')
value='(external.input_5 ⟨initialTransitionIndex external, by have := initialTransitionIndex_lt hrun.1; omega⟩).toNat'
s=s.replace('tagOnePrivate [] 1','tagState [] 1').replace('(fun k ↦ reducePoly modulus_0 8 (unitPair tp k) • G)',f'(fun k ↦ reducePoly modulus_0 8 (Xe (2 * {value}) * unitPair tp k) • G)')
s=s.replace('sequential_generatedRoot_79.w_363_','sequential_generatedRoot_79.w_514_')
s=s.replace('Stage_obfuscate.comb_pub_source_132','Stage_obfuscate.comb_pub_source_181')
s=s.replace('  obtain ⟨ex, hex, hprivate⟩ := private_source_at_lanes cS hbS S','''  obtain ⟨ex, hex, htrans⟩ := transition_run hrun.1 octx hin hob witness cS hctx hbS x hxbit htp hG S
  have hkey := (refresh_keys_run octx hin hob witness x hxbit cS hctx hbS cL hlctx hbL).1''')
s=s.replace('refreshed_step_run_97','refreshed_step_run_98').replace('(xv := unitPair tp)',f'(xv := fun k ↦ Xe (2 * {value}) * unitPair tp k)').replace('(Bex := 1)','(Bex := initialTransitionBound)')
s=s.replace('_132','_181').replace('decoder_gadgets_97','decoder_gadgets_98')
a=s.index('  · intro w1 out hb1',s.index('    simpa only [hg] using h\n'))
b=s.index('  · exact hhint',a)
s=s[:a]+'''  · intro w1 out hb1 jk hjk w2 o2 hb2 jcol hcol w3 o3 hb3 jp hp w4 oe hbe wo hbo
    have hk := Stage_obfuscate.state_source_key_181 hjk hcol hp cS cL wo hbo hkey
    have hg := (decoder_gadgets_98 _ hbe hG).2
    rw [state_source_wire cS 0 jk jcol hjk w1 w2 w3 hb3, hk, hg]
    exact htrans ⟨jk, hjk⟩
'''+s[b:]
s=s.replace('  apply refreshed_step_run_98', """  have hdest : sequential_generatedRoot_79.w_367_0 cS = sequential_generatedRoot_79.w_308_0 cS := by
    simp only [sequential_generatedRoot_79.w_367_0, sequential_generatedRoot_79.w_308_0,
      hctx, refreshStepInputs]
  rw [← hdest]
  apply refreshed_step_run_98""")
s=s.replace('initialSamplerBound, Backend.layout0','initialSamplerBound, initialTransitionBound, Backend.layout0')
(p/'proof/LHStateRefreshRun.lean').write_text(s)
print('Emitted LHStateRefreshRun')
