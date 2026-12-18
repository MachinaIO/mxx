#!/usr/bin/env python3
"""Close actual label decoder 99 from the shared normalized encrypted hash source.

Choose the bounded clear monomial and source error once before entering any
component, column or prime loop. Actual key/source transports discharge every
lane premise and all five concrete decoder noise margins are checked.
Usage: gen_lh_label_refresh_run.py
"""
from lh_nest import P
s=(P/'proof/LHPubRefreshRun.lean').read_text()
s=s.replace('import LHRefreshStepObjectRun104','import LHRefreshStepObjectRun99\nimport LHLabelSourceWire\nimport LHLabelSourceKeyRun\nimport LHHashLabelRun')
s=s.replace('gen_lh_pub_refresh_run.py','gen_lh_label_refresh_run.py').replace('public-one refresh','label refresh').replace('The actual public-one output','The actual label output').replace('theorem pub_refresh_run','theorem label_refresh_run')
s=s.replace('    {G : ExactMatrix', '''    {L : RegularLayout modulus_0} (hL : Backend.backend.regularLayout modulus_0 8 = some L)
    (hexact : L.droppedModuli = 0) (hm : 1 * L.digitCount = 25)
    {G : ExactMatrix''',1)
s=s.replace('    (htp :', '''    (hs : Stage_obfuscate.generatedRoot.w_37_0 octx 0 0 = reducePoly modulus_0 8 sm)
    (htp :''',1)
a=s.index('    Rel newMask');b=s.index(' := by',a)
s=s[:a]+'''    ∃ e : Nat, e < 16 ∧
      Rel newMask (rootKey model (sequential_generatedRoot_79.w_308_0 cS)
        tagLabel [.bytes wMember, .integer 0] 1)
        (fun k ↦ reducePoly modulus_0 8 (Xe e * unitPair newMask k) • G)
        ![sequential_generatedRoot_79.w_707_0 cS 0, sequential_generatedRoot_79.w_707_1 cS 0] 1 ∧
      sequential_generatedRoot_79.w_787_0 cS 0 = (fun _ _ ↦ reducePoly modulus_0 8 (Xe e))'''+s[b:]
s=s.replace('comb_pub_source_134','comb_pub_source_187').replace('_134','_187').replace('decoder_gadgets_104','decoder_gadgets_99')
a=s.index('  let ex :');b=s.index('  obtain ⟨eb',a)
Braw='(331760 * ((25+25)*8*(4*((25+25)*8*(L.base/2)) + 4)*(L.base/2)) + 20736)'
Bex=f'((25+25)*8*{Braw}*(L.base/2)+initialSamplerBound)'
s=s[:a]+f'''  obtain ⟨e, he, Hraw, HP, Hpublished⟩ := hash_label_run_with_raw octx hin hob witness hbroot
    cS hctx hbS hs hL hexact hm hG S
  have hmono : SmulGain (Xe e) 1 := smulGain_root_pow (n := 8) (by norm_num) e
  obtain ⟨ex, hex, Hsource⟩ := label_source_model cS hbS hL hexact hm hG S heg hrow Hraw hmono
  refine ⟨e, he, ?_, Hpublished⟩
'''+s[b:]
a=s.index('  have hdest :');b=s.index('    0 (by decide)',a)
s=s[:a]+'''  have hdest : sequential_generatedRoot_79.w_518_0 cS = sequential_generatedRoot_79.w_308_0 cS := by
    simp only [sequential_generatedRoot_79.w_518_0, sequential_generatedRoot_79.w_308_0,
      hctx, refreshStepInputs]
  rw [← hdest]
  apply refreshed_step_run_99 hrun octx hin hob witness hbroot cS hctx hbS x hxbit cL hlctx hbL
'''+s[b:]
s=s.replace('(xv := unitPair newMask)','(xv := fun j ↦ Xe e * unitPair newMask j)').replace('(Bex := initialSamplerBound)',f'(Bex := {Bex})')
a=s.index('  · intro w1 out hb1',s.index('    simpa only [hg] using h\n'));b=s.index('  · exact hhint',a)
s=s[:a]+'''  · intro w1 out hb1 jk hjk w2 o2 hb2 jcol hcol w3 o3 hb3 jp hp w4 oe hbe wo hbo
    have hk := label_source_keys_run hrun octx hin hob witness hbroot cS hctx hbS
      x hxbit cL hlctx hbL hL hexact hm jk jcol jp hjk hcol hp wo (by simpa only [Nat.zero_mul, Nat.zero_add] using hbo)
    have hg := (decoder_gadgets_99 _ hbe hG).2
    have hseed : sequential_generatedRoot_79.w_41_0 cS = sequential_generatedRoot_79.w_345_0 cS := by
      simp only [sequential_generatedRoot_79.w_41_0, sequential_generatedRoot_79.w_345_0,
        hctx, refreshStepInputs]
    rw [label_source_wire cS jk jcol hjk w1 w2 w3 hb3 hL hexact hm hseed HP, hg]
    dsimp only [Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_63_0,
      Stage_obfuscate.parallel_parallel_generatedRoot_100_187.w_280_0, octx_187] at hk ⊢
    rw [hk]
    exact Hsource ⟨jk, hjk⟩
'''+s[b:]
# The exact layout is unique; use it to normalize the concrete noise budget.
s=s.replace('  · intro w1 out hb1 jk hjk w2 o2 hb2 jcol hcol w3 o3 hb3 jp hp w4 oe hbe wo hbo\n    interval_cases jp', '''  · intro w1 out hb1 jk hjk w2 o2 hb2 jcol hcol w3 o3 hb3 jp hp w4 oe hbe wo hbo
    have hlayout : L = Backend.layout0 := by simpa [Backend.backend] using hL.symm
    subst L
    interval_cases jp''')
(P/'proof/LHLabelRefreshRun.lean').write_text(s)
print('Generated actual label decoder run')
