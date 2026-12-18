#!/usr/bin/env python3
"""Close helper refreshes using shared sampler witnesses and column-local source errors.

Connect the local-error row/object/step assembly to the actual helper source LUT,
then discharge all concrete CRT margins for each of the eight helper members.
Usage: gen_lh_helper_refresh_run.py <package dir>
"""
import sys
from pathlib import Path
p=Path(sys.argv[1]);s=(p/'proof/LHPrivateRefreshRun.lean').read_text()
s=s.replace('import LHRefreshStepObjectRun97','import LHHelperStepLocal\nimport LHHelperSourceRun').replace('import LHPrivateSource\n','')
s=s.replace('gen_lh_private_refresh_run.py','gen_lh_helper_refresh_run.py').replace('private-one refresh','helper refresh').replace('actual private-one output','actual helper output').replace('theorem private_refresh_run','theorem helper_refresh_run')
s=s.replace('    {G : ExactMatrix','    (jm : Nat) (hjm : jm < 8)\n    {G : ExactMatrix',1)
a=s.index(' :\n    Rel newMask');s=s[:a]+s[a:].replace(' :\n    Rel newMask','''
    (hfull : Rel sm ![![sequential_generatedRoot_79.w_301_0 cS, sequential_generatedRoot_79.w_301_1 cS],
      ![sequential_generatedRoot_79.w_301_2 cS, sequential_generatedRoot_79.w_301_3 cS]]
      (fun j ↦ reducePoly modulus_0 8 (newMask * unitPair tp j) • G)
      ![sequential_generatedRoot_79.w_301_4 cS, sequential_generatedRoot_79.w_301_5 cS]
      initialSamplerBound) :
    Rel newMask''',1)
s=s.replace('tagOnePrivate [] 1','tagHelper [.integer (Int.ofNat (2 * jm + 1))] 1').replace('(unitPair tp k)', '(unitPair (helperMask (2 * jm + 1) newMask) k)')
s=s.replace('w_363_0 cS 0','w_771_0 cS ⟨jm, hjm⟩').replace('w_363_1 cS 0','w_771_1 cS ⟨jm, hjm⟩')
s=s.replace('  obtain ⟨ex, hex, hprivate⟩ := private_source_at_lanes cS hbS S\n','').replace('_132','_195').replace('decoder_gadgets_97','decoder_gadgets_103')
a=s.index('  apply refreshed_step_run_97')
s=s[:a]+'''  have hdest : sequential_generatedRoot_79.w_764_0 cS = sequential_generatedRoot_79.w_308_0 cS := by
    simp only [sequential_generatedRoot_79.w_764_0, sequential_generatedRoot_79.w_308_0,
      hctx, refreshStepInputs]
  have hmember : MxxIR.selectInt (Int.fdiv (2 * Int.ofNat jm + Int.ofNat 0) 2)
      [1, 3, 5, 7, 9, 11, 13, 15] = Int.ofNat (2 * jm + 1) := by
    have h : ∀ m : Nat, m < 8 → MxxIR.selectInt (Int.fdiv (2 * Int.ofNat m + Int.ofNat 0) 2)
        [1, 3, 5, 7, 9, 11, 13, 15] = Int.ofNat (2 * m + 1) := by
      intro m hm
      interval_cases m <;> rfl
    exact h jm hjm
  rw [← hdest, ← hmember]
'''+s[a:]
s=s.replace('apply refreshed_step_run_97','apply helper_step_local').replace('    0 (by decide) hG','    jm hjm hG').replace('(xv := unitPair tp)', '(xv := unitPair (helperMask (2 * jm + 1) newMask))').replace(' (ex := ex)','').replace('(Bex := 1)', '(Bex := initialHelperLutBound)')
s=s.replace(' (fun _ _ _ j hj _ _ _ ↦ hex ⟨j, hj⟩)','')
s=s.replace('0 * 250 + jk * 125','jm * 250 + jk * 125')
a=s.index('  · intro w1 out hb1',s.index('  · intro w1 out hb1',s.index('  · intro w1 out hb1')+1)+1)
b=s.index('  · exact hhint',a)
s=s[:a]+'''  · intro w1 out hb1 jk hjk w2 o2 hb2 jcol hcol w3 o3 hb3
    obtain ⟨ex, hex, hsource⟩ := helper_source_run octx hin hob witness cS hctx hbS x hxbit cL hlctx hbL
      jm jk jcol hjm hjk hcol w1 w2 w3 hb3 hG htp S hfull
    refine ⟨ex, hex, ?_⟩
    intro jp hp w4 oe hbe wo hbo
    have h := hsource jp hp w4 hbe wo hbo
    have hg := (decoder_gadgets_103 _ hbe hG).2
    simpa only [hg] using h
'''+s[b:]
s=s.replace('[initialSamplerBound, Backend.layout0','[initialHelperLutBound, initialSamplerBound, Backend.layout0')
# The destination tag normalization does not change the helper polynomial in xv.
(p/'proof/LHHelperRefreshRun.lean').write_text(s);print('Emitted LHHelperRefreshRun')
