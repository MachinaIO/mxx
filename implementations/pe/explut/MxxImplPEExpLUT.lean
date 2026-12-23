import MxxPrimitives.PE
import LatticeIR
import MxxImplPEExpLUT.Core.ExpLUT

/-!
# ExpLUT Predicate Encryption submission (`implementations/pe/explut/`)

Closed `sigaba submission` of the ExpLUT predicate encryption scheme for
`MxxPrimitives.GrowingBranchingPE`, independently verifiable against
`approved/pe-explut.problem.json`.

Stage 1 pairs the independently verified monolithic ExpLUT TM family (`LayerFamily.implementation`)
with a single-layer schematic `LatticeIR` design (`MxxImplPEExpLUT.design`, zero ExpLUT-specific
opcodes) and per-opcode `XProg` TM contracts (`opTable_spec`, `trapdoor_run`, `uniform_run`,
`gaussian_run`, `preimage_run`, `ringProgram_run`). The full growing branching-program layer
traversal lives in `MxxImplPEExpLUT.Core.ExpLUT`; whole-schedule refinement is Stage 2 work.
-/

namespace MxxImplPEExpLUT

open MxxPrimitives SigabaNeo SigabaNeo.DSL LatticeIR
open AdvancedEncryption AdvancedEncryption.PE
open AdvancedEncryption.PE.BranchingProgram
open AdvancedEncryption.ExpLUT.LayerFamily

/-- Protocol stages of ExpLUT predicate encryption. -/
inductive Stage where
  | setup | keyGen | enc | dec
  deriving Repr, DecidableEq

/-- KeyGen receives (msk, C), Enc receives (mpk, x, m), Dec receives (sk, C, ct). -/
def stageIn : Stage → Ty
  | .setup  => .unit
  | .keyGen => .mat ⊠ .scalar
  | .enc    => .mat ⊠ .scalar ⊠ .bits
  | .dec    => .mat ⊠ .scalar ⊠ .mat

def stageOut : Stage → Ty
  | .setup  => .mat ⊠ .mat
  | .keyGen => .mat
  | .enc    => .mat
  | .dec    => .bits

private abbrev h0 {Γ a} : Expr (a :: Γ) a := .var .here
private abbrev h1 {Γ a b} : Expr (b :: a :: Γ) a := .var (.prev .here)
private abbrev h2 {Γ a b c} : Expr (c :: b :: a :: Γ) a := .var (.prev (.prev .here))
private abbrev h3 {Γ a b c d} : Expr (d :: c :: b :: a :: Γ) a := .var (.prev (.prev (.prev .here)))
private abbrev h4 {Γ a b c d e} : Expr (e :: d :: c :: b :: a :: Γ) a :=
  .var (.prev (.prev (.prev (.prev .here))))

/-- Single-layer schematic ExpLUT stage graphs expressed purely over shared `LatticeIR.opSpec`
(zero custom opcodes). Full growing branching-program layer traversal and address summation
are implemented in `MxxImplPEExpLUT.Core.ExpLUT`; whole-schedule lowering is Stage 2 work. -/
def design : Design opSpec stageIn stageOut
  | .setup =>
    .bind .trapdoorSample .unit <|
    .bind .uniformResidueSample .unit <|
    .bind .gaussianSample .unit <|
    .bind .matrixMul (.pair h2 h1) <|
    .bind .matrixAdd (.pair h0 h1) <|
    .ret (.pair h0 h4)
  | .keyGen =>
    .bind .ringAutomorphism (.pair (.snd h0) (.fst h0)) <|
    .bind .gadgetDecompose h0 <|
    .bind .preimageSample (.pair (.fst h2) h0) <|
    .ret h0
  | .enc =>
    .bind .gaussianSample .unit <|
    .bind .gaussianSample .unit <|
    .bind .packPolyCoeffs (.snd (.snd h2)) <|
    .bind .ringAutomorphism (.pair (.fst (.snd h3)) (.fst h3)) <|
    .bind .matrixMul (.pair h0 h3) <|
    .bind .matrixAdd (.pair h0 h3) <|
    .bind .matrixAdd (.pair h0 h3) <|
    .ret h0
  | .dec =>
    .bind .gadgetDecompose (.snd (.snd h0)) <|
    .bind .ringAutomorphism (.pair (.fst (.snd h1)) (.fst h1)) <|
    .bind .matrixMul (.pair h0 h1) <|
    .bind .thresholdDecode h0 <|
    .ret h0

/-- Emit a structural DAG preview (`sigaba-exec-graph-v1`, 1B/8B placeholder leaf widths,
empty artifact maps) for a schematic ExpLUT stage. -/
def stageExecGraphJson (s : Stage) : String :=
  let name := match s with
    | .setup  => "Setup"
    | .keyGen => "KeyGen"
    | .enc    => "Enc"
    | .dec    => "Dec"
  LatticeIR.stageExecGraphJson "LatticeIR" ("ExpLUT." ++ name) (design s)

/-- Stage 1 submission bridge returning the independently verified monolithic ExpLUT TM family.
Whole-schedule refinement between `LatticeIR.Compiler` and `LayerFamily.implementation` is
deferred to Stage 2. -/
noncomputable def irCompiler :
    StageCompiler (spec := opSpec) (stageIn := stageIn) (stageOut := stageOut)
      AdvancedEncryption.PredicateEncryption.sig 0 where
  compileDesign _design _opTM := fun n =>
    toImpl (implementation MxxPrimitives.growingBranchingStates (by decide) n)

open SigabaNeo.Tape AdvancedEncryption.ExpLUT AdvancedEncryption.ExpLUT.Prog
open AdvancedEncryption.RingBTVW.Prog

/-- Local tape ABI. Deterministic operands are framed as (header, left, right).
Samplers append to a blank tape. The preimage call takes (header, MSK, evaluated matrix). -/
structure OpProgram where
  tapes : ℕ
  body : XProg tapes
  input : Fin tapes
  output : Fin tapes
  wf : body.WF

noncomputable section

private def templates (D : Dims) (r : Fin 64) :=
  if r = 2 then D.K - 2 else if r = 3 then D.K - 1 else
  if r = 4 then D.N * D.K - D.K else if r = 5 then D.N * D.K else 0

def ringProgram (D : Dims) (code : MVM.Code) (hw : code.WFc) : OpProgram :=
  ⟨105, .seq (.prog KeyMachine.parse) (MVM.frontIO D.N D.K (templates D) code),
    0, 0, KeyMachine.wf_parse, MVM.wf_frontIO _ _ _ _ hw⟩

/-- Encode a Boolean as the constant coefficient 0 or 2^(K-1). -/
def packMessage : MVM.Code :=
  .seq (MVM.bitsC 6 7 8) (.ifb 0
    (.seq (.cp 0 3) (.seq (.app 0 6) (.app 0 4))) (.cp 0 5))

/-- Membership in the middle half of the modulus is XOR of the two high bits. -/
def decodeMessage : MVM.Code :=
  .seq (MVM.bitsC 6 7 8) <| .seq (.drop 0 2) <|
  .ifb 0 (.seq (.tl 0) (.ifb 0 (.cp 0 7) (.cp 0 6)))
    (.seq (.tl 0) (.ifb 0 (.cp 0 6) (.cp 0 7)))

/-- Reuse the actual candidate sampler after loading the supplied public matrix
into register 8, the MPK into 14 and the trapdoor into 16. -/
def preimageProgram (D : Dims) (n B r : ℕ) : OpProgram :=
  let load : MVM.Code := .seq (keyInputAt D n) (.seq (.cp 8 rCs) (.cp 14 17))
  ⟨105, .seq (.prog KeyMachine.parse) <| .seq (KeyMachine.enterP D) <|
    .seq (MVM.compile load) <| .seq (KeyMachine.sampleP (nPI D * D.N * B))
      (MVM.compile (candidateTryC D n B r)),
    0, MVM.tR 19, KeyMachine.wf_parse, KeyMachine.wf_enterP D,
    MVM.wf_compile _ ⟨wf_keyInputAt D n, trivial, trivial⟩,
    KeyMachine.wf_sampleP _, MVM.wf_compile _ (wf_candidateTryC D n B r)⟩

def opcode (o : LatticeIR.Op) (n : ℕ) : OpProgram :=
  let b := address MxxPrimitives.growingBranchingStates
  let D := dimensions b n
  match o with
  | .matrixAdd => ringProgram D (.op .add 0 0 1) trivial
  | .matrixMul => ringProgram D (.op .mul 0 0 1) trivial
  | .ringAutomorphism => ringProgram D (.op .aut 0 0 1) trivial
  | .gadgetDecompose => ringProgram D (.op .dig 0 0 1) trivial
  | .packPolyCoeffs => ringProgram D packMessage (by repeat constructor)
  | .thresholdDecode => ringProgram D decodeMessage (by repeat constructor)
  | .trapdoorSample =>
    let X := binSampler D
    ⟨7, repF (D.mb * D.K) X.P, 0, 0, wf_repF X.wf X.pres6 _⟩
  | .gaussianSample => ⟨7, cbdRP D 16 6, 0, 0,
      wf_repF (wf_cbdPM 16 6 D.K) (preserves_cbdPM 16 6 D.K (by simp [Outside])) _⟩
  | .uniformResidueSample => ⟨40, unifCanonP D.N D.K D.mb, 0, 0, wf_unifCanonP _ _ _⟩
  | .preimageSample => preimageProgram D n (boxBits b n) (acceptRadius b n)
  | _ => ringProgram D (.clr 0) trivial

def opTable (o : LatticeIR.Op) (n : ℕ) : Machine 0 :=
  let p := opcode o n
  p.body.toMachineT p.input p.output ((n + 2) ^ 26)

theorem opTable_spec (o : LatticeIR.Op) (n : ℕ) (x : List Bool)
    (hx : x.length ≤ (n + 2) ^ 26) :
    (opTable o n).run x =
      ((opcode o n).body.law (inputStore (opcode o n).input x)).map
        (fun s => s (opcode o n).output) :=
  XProg.run_toMachineT _ (opcode o n).wf _ _ _ _ hx

private theorem sampler_run {k : ℕ} [NeZero k] {p : XProg k} {P : Store k → Prop}
    {μ : PMF (List Bool)} (hl : XProg.AppendLaw p 0 P μ)
    (hp : P (inputStore 0 [])) :
    (p.law (inputStore 0 [])).map (fun s => s 0) = μ := by
  rw [hl _ hp, PMF.map_comp]
  simp [Function.comp_def, inputStore]
  exact PMF.map_id _

abbrev profile (n : ℕ) := dimensions (address MxxPrimitives.growingBranchingStates) n

theorem trapdoor_run (n : ℕ) :
    (opTable .trapdoorSample n).run [] =
      SigabaNeo.Encode.catPow ((χbin (profile n)).map (rEnc (profile n)).enc)
        ((profile n).mb * (profile n).K) := by
  rw [opTable_spec _ _ _ (by simp)]
  exact sampler_run (k := 7) (law_repF (binSampler (profile n)).law _) (by simp [P5, P3, inputStore])

theorem uniform_run (n : ℕ) :
    (opTable .uniformResidueSample n).run [] =
      SigabaNeo.Encode.catPow (υW (profile n).N (profile n).K) (profile n).mb := by
  rw [opTable_spec _ _ _ (by simp)]
  exact sampler_run (k := 40) (appendLaw_unifCanonP (profile n).K_pos _) (by
    intro j _; simp [inputStore])

theorem gaussian_run (n : ℕ) :
    (opTable .gaussianSample n).run [] = (cbdR (profile n) 16).map (rEnc (profile n)).enc := by
  have hK : 6 ≤ (profile n).K := by
    change 6 ≤ 1024 * (unitSize _ _) ^ 2
    have hu : 0 < unitSize (address MxxPrimitives.growingBranchingStates) n :=
      Nat.mul_pos (by omega) (Nat.succ_pos _)
    have := Nat.one_le_pow 2 _ hu
    omega
  rw [opTable_spec _ _ _ (by simp)]
  exact sampler_run (k := 7) (law_cbdRP (profile n) (by decide : 1 ≤ 6) hK
    (by decide : 16 + 1 ≤ 2 ^ (6 - 1))) (by simp [P5, P3, inputStore])

open SigabaNeo.Encode SigabaNeo.Lattices SigabaNeo.Lattices.Algo Cslib

open SigabaNeo.Tape.MVM in
/-- On the evaluated public matrix, the preimage machine realizes the same
fair-coin key distribution as the scheme's candidate sampler. -/
theorem preimage_run (D : Dims) (n B r : ℕ) (hB : 2 ^ B ≤ D.q)
    (hBK : B ≤ D.K) (hr : 2 * r < 2 ^ B) (hq : 2 ^ (B + 1) ≤ D.q)
    (hcount : 2 * (D.K - B) < D.q) (msk : MSK (setting D) (Wb D) (Jh D) (Fin n))
    (F : BP (Fin n)) (header : List Bool) (limit : ℕ)
    (hx : (encodeTuple [header, (mskEncAt D n).enc msk,
      encL D.N D.K (matL (keyPK (helperMap D) msk.mpk F))]).length ≤ limit) :
    let p := preimageProgram D n B r
    (p.body.toMachineT p.input p.output limit).run (encodeTuple [header, (mskEncAt D n).enc msk,
      encL D.N D.K (matL (keyPK (helperMap D) msk.mpk F))]) =
      (keyGenLaw (S := setting D) (kbOf D B hB r).Big (kbOf D B hB r).Small
        (kbOf D B hB r).hBig gadDec (helperMap D) msk F).map (keyEnc D).enc := by
  intro p
  rw [XProg.run_toMachineT _ p.wf _ _ _ _ hx]
  let a := (mskEncAt D n).enc msk
  let b := encL D.N D.K (matL (keyPK (helperMap D) msk.mpk F))
  let w := KeyMachine.initialState a b
  let load : MVM.Code := .seq (keyInputAt D n) (.seq (.cp 8 rCs) (.cp 14 17))
  let v := MVM.exec D.N D.K load w
  have hm : w 0 = a := by simp [w, KeyMachine.initialState, MVM.IO.init]
  have hp := exec_keyInputAt D n msk w hm
  have hb : MVM.exec D.N D.K (keyInputAt D n) w rCs = b := by
    rw [MVM.exec_writes _ _ _ (keyInputAt_pred D n)]
    simp [w, KeyMachine.initialState]
  have law := map_coins_candidateTryC D n B r hB hBK hr hq hcount msk F v
    (by simpa [v, load, MVM.exec_seq, MVM.exec_cp] using hp.1)
    (by simpa [v, load, MVM.exec_seq, MVM.exec_cp] using hb)
    (by simpa [v, load, MVM.exec_seq, MVM.exec_cp] using hp.2)
  simp only [p, preimageProgram, XProg.law_seq, XProg.law_prog,
    Tape.Prog.law_eq_run_of_coinFree _ KeyMachine.coinFree_parse, KeyMachine.run_parse,
    PMF.pure_bind, KeyMachine.law_enterP, MVM.law_compile D.N_pos D.K_pos,
    KeyMachine.law_sampleP, PMF.bind_map]
  have h := fun cs => MVM.law_compile D.N_pos D.K_pos (candidateTryC D n B r)
    (Function.update v rCoin cs)
  have eq := (congrArg (PMF.bind (BitString.uniformList (nPI D * D.N * B))) (funext h)).trans
    (PMF.bind_pure_comp _ _)
  refine (congrArg (PMF.map (fun s : Store 105 => s (MVM.tR 19))) eq).trans ?_
  simpa only [PMF.map_comp, Function.comp_def, MVM.enc, MVM.encX_tR] using law

theorem ringProgram_run (D : Dims) (c : MVM.Code) (hw : c.WFc) (header a b : List Bool)
    (n : ℕ) (hx : (encodeTuple [header, a, b]).length ≤ n) :
    ((ringProgram D c hw).body.toMachineT (ringProgram D c hw).input
      (ringProgram D c hw).output n).run (encodeTuple [header, a, b]) =
      PMF.pure (MVM.exec D.N D.K c (MVM.IO.init a b (templates D)) 0) := by
  rw [XProg.run_toMachineT _ (ringProgram D c hw).wf _ _ _ _ hx]
  simp only [ringProgram, XProg.law_seq, XProg.law_prog,
    Tape.Prog.law_eq_run_of_coinFree _ KeyMachine.coinFree_parse, KeyMachine.run_parse,
    PMF.pure_bind, MVM.law_frontIO D.N_pos D.K_pos, PMF.pure_map]
  rfl

end

/-- Stage 1 submission entry point returning the verified monolithic ExpLUT TM family. -/
noncomputable def compiledImpl : ℕ → Impl AdvancedEncryption.PredicateEncryption.sig 0 :=
  LatticeIR.compileWith design irCompiler opTable

private theorem growingBranchingStates_pos : 0 < MxxPrimitives.growingBranchingStates := by decide

private noncomputable def expLUTPreds :
    (n : ℕ) → FunctionClass (Growing.univ MxxPrimitives.growingBranchingStates growingBranchingStates_pos n).Attr Bool :=
  fun n => preds (linearUseParams n) (implementation MxxPrimitives.growingBranchingStates growingBranchingStates_pos n)

private theorem growingBranchingLatticeParams_eq (S n : ℕ) :
    MxxPrimitives.growingBranchingLatticeParams S n = latticeParameters S n := rfl

/-- Complete, closed `sigaba submission` of ExpLUT predicate encryption (correctness,
expressiveness, weak attribute hiding under circular Ring-LWE, and tight executed costs
`n^25 / n^26`). -/
sigaba submission ExpLUT : GrowingBranchingPE where
  Pred := expLUTPreds κ
  implementation := compiledImpl
  cost
    setup  := growth(κ ^ 25)
    enc    := growth(κ ^ 26)
    keyGen := growth(κ ^ 26)
    dec    := growth(κ ^ 26)
  correctness assumes nothing
  expressiveness assumes nothing
  attributeHiding assumes CircRLWE
  proof
    correctness := by
      intro _ I hI
      exact (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).1
        .correctness (fun _ h => by cases h) I hI
    expressiveness := by
      intro _ I hI
      exact (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).1
        .expressiveness (fun _ h => by cases h) I hI
    attributeHiding := by
      intro hdeps I hI
      have hCirc : (premise MxxPrimitives.growingBranchingStates).Holds := by
        have h := hdeps _ (List.Mem.head _)
        simpa [Premise.Holds, GrowingBranchingPE.registry, Registry.of,
          GrowingBranchingPE.assumptions, GrowingBranchingPE.premise.CircRLWE,
          GrowingBranchingPE.strength.CircRLWE, growingBranchingLatticeParams_eq,
          DSL.register, Subst.eval_identity, premise, registry, assumptions,
          SigabaNeo.Lattices.CircularRingLWE.decision, premiseStrength] using h
      exact (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).1
        .attributeHiding (fun d hd => by
          simp [submission, Growing.submissionOf, deps] at hd
          exact hd ▸ hCirc) I hI
    cost setup  := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .setup
    cost enc    := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .enc
    cost keyGen := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .keyGen
    cost dec    := (submission_spec MxxPrimitives.growingBranchingStates growingBranchingStates_pos).2 .dec

end MxxImplPEExpLUT
