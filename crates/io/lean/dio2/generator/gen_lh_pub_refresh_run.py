#!/usr/bin/env python3
"""Close public-one refresh from the shared sampler row and the initial public row.

Select the same fixed sampler/public error vector in every independent decoder
body. Derive actual key selections and prove all concrete decoder margins.
Usage: gen_lh_pub_refresh_run.py <package dir>
"""
import sys
from pathlib import Path
p=Path(sys.argv[1]);s=(p/'proof/LHPrivateRefreshRun.lean').read_text()
s=s.replace('import LHRefreshStepObjectRun97','import LHRefreshStepObjectRun104\nimport LHPubSource')
s=s.replace('gen_lh_private_refresh_run.py','gen_lh_pub_refresh_run.py').replace('private-one refresh','public-one refresh').replace('The actual private-one output','The actual public-one output').replace('theorem private_refresh_run','theorem pub_refresh_run')
s=s.replace('tagOnePrivate [] 1','tagLabel [.bytes wMember, .integer 1] 1').replace('(fun k ↦ reducePoly modulus_0 8 (unitPair tp k) • G)','(fun k ↦ reducePoly modulus_0 8 (unitPair newMask k) • G)')
s=s.replace('sequential_generatedRoot_79.w_363_','sequential_generatedRoot_79.w_776_')
s=s.replace('Stage_obfuscate.comb_pub_source_132','Stage_obfuscate.comb_pub_source_134')
s=s.replace('  obtain ⟨ex, hex, hprivate⟩ := private_source_at_lanes cS hbS S','''  let ex : Fin 2 → ErrorMatrix 8 1 25 := ![eg, ep]
  have hex : ∀ j, CoeffBound (ex j) initialSamplerBound := by
    intro j
    fin_cases j
    · exact heg
    · exact coeffBound_mono hep (by norm_num [initialSamplerBound, Backend.layout0])''')
s=s.replace('  apply refreshed_step_run_97','''  have hdest : sequential_generatedRoot_79.w_775_0 cS = sequential_generatedRoot_79.w_308_0 cS := by
    simp only [sequential_generatedRoot_79.w_775_0, sequential_generatedRoot_79.w_308_0,
      hctx, refreshStepInputs]
  rw [← hdest]
  apply refreshed_step_run_104''').replace('(xv := unitPair tp)','(xv := unitPair newMask)').replace('(Bex := 1)','(Bex := initialSamplerBound)')
s=s.replace('_132','_134').replace('decoder_gadgets_97','decoder_gadgets_104')
a=s.index('  · intro w1 out hb1',s.index('    simpa only [hg] using h\n'))
b=s.index('  · exact hhint',a)
s=s[:a]+'''  · intro w1 out hb1 jk hjk w2 o2 hb2 jcol hcol w3 o3 hb3 jp hp w4 oe hbe wo hbo
    have hk := Stage_obfuscate.pub_source_keys_134 hjk hcol hp cL wo hbo
    have hg := (decoder_gadgets_104 _ hbe hG).2
    have hseed : Stage_obfuscate.parallel_parallel_generatedRoot_100_134.w_5_0
        (octx_134 (i := 0 * 250 + jk * 125 + jcol * 5 + jp) cL wo) = sequential_generatedRoot_79.w_345_0 cS := by
      simpa only [octx_134_w_5_0] using ag_he_w_345_0.symm
    have h := hpub x _ (octx_134 (i := 0 * 250 + jk * 125 + jcol * 5 + jp) cL wo) hbo hseed
    rw [pub_source_wire cS 0 jk jcol hjk w1 w2 w3 hb3, hk, hg]
    interval_cases jk
    · simpa [ex, unitPair] using hsampler
    · simpa [ex, unitPair] using h
'''+s[b:]
(p/'proof/LHPubRefreshRun.lean').write_text(s)
print('Emitted LHPubRefreshRun')
