#!/usr/bin/env python3
"""Close the actual hint refresh using the zero object source and shared sampler.

Use source/key selection Facts rather than assuming the hint decoder's zero rows.
Select fixed public/hint errors before the independent column/prime witnesses.
Usage: gen_lh_hint_refresh_run.py <package dir>
"""
import sys
from pathlib import Path
p=Path(sys.argv[1]);s=(p/'proof/LHPrivateRefreshRun.lean').read_text()
s=s.replace('import LHRefreshStepObjectRun97','import LHRefreshedHintRun\nimport LHHintZeroSource')
s=s.replace('gen_lh_private_refresh_run.py','gen_lh_hint_refresh_run.py').replace('private-one refresh','hint refresh').replace('The actual private-one output has coefficient error bound one under the new sampler mask.','The actual hint output has coefficient error bound one under the new sampler mask.').replace('theorem private_refresh_run','theorem hint_refresh_run')
a=s.index('    Rel newMask');b=s.index(' := by',a)
s=s[:a]+'''    ∃ eb : ErrorMatrix 8 1 54, CoeffBound eb 1 ∧
      sequential_generatedRoot_79.w_785_0 cS = maskPart (reducePoly modulus_0 8 newMask)
        (anchorRow (sequential_generatedRoot_79.w_780_0 cS 0)) + reduceMatrix modulus_0 8 1 54 eb'''+s[b:]
s=s.replace('Stage_obfuscate.comb_pub_source_132','Stage_obfuscate.comb_pub_source_197')
s=s.replace('  obtain ⟨ex, hex, hprivate⟩ := private_source_at_lanes cS hbS S','')
s=s.replace('refreshed_step_run_97','refreshed_hint_run').replace('    0 (by decide) hG','    hG').replace('(xv := unitPair tp) (eg := fun _ ↦ eg) (e₁ := fun _ ↦ ep) (ex := ex)','(xv := 0) (eg := eg) (e₁ := ep) (ex := 0)').replace('(Bex := 1)','(Bex := 0)')
s=s.replace('(fun _ _ _ _ _ _ _ _ ↦ heg) (fun _ _ _ _ _ _ _ _ ↦ hep) (fun _ _ _ j hj _ _ _ ↦ hex ⟨j, hj⟩)','heg hep coeffBound_zero\'')
s=s.replace('_132','_197').replace('decoder_gadgets_97','decoder_gadgets_353')
s=s.replace('intro w1 out hb1 jk hjk w2 o2 hb2 jcol hcol w3 o3 hb3 jp hp w4 oe hbe wo hbo','intro jcol hcol w1 o3 hb3 jp hp w2 oe hbe wo hbo').replace('0 * 250 + jk * 125 + jcol * 5 + jp','jcol * 5 + jp')
a=s.index('  · intro jcol',s.index('    simpa only [hg] using h\n'));b=s.index('  · exact hhint',a)
s=s[:a]+'''  · intro jcol hcol w1 o3 hb3 jp hp w2 oe hbe wo hbo
    have hs := hint_zero_source _ hb3
    have hk := Stage_obfuscate.hint_zero_source_keys _ hbo
    rw [hs, hk.1, hk.2]
    simp only [maskPart, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_fin_one,
      map_zero, zero_smul, smul_zero, add_zero, sub_zero]
    funext i j
    change (0 : ExactPoly modulus_0 8) = 0 + reducePoly modulus_0 8 0
    simp
'''+s[b:]
s=s.replace('  · rfl\n  · exact htp','  · rfl\n  · rfl\n  · exact htp')
(p/'proof/LHHintRefreshRun.lean').write_text(s)
print('Emitted LHHintRefreshRun')
